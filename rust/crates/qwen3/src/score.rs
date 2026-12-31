//! The reranker's label logits: a prompt's final-normed last row dotted in f64
//! with head rows read on the host.
//!
//! Port of `zig/src/families/qwen3/score.zig` (357 lines).

use std::collections::HashMap;
use std::path::Path;

use crate::names;

/// Labels one call may ask for: a reranker asks two, a decision a few options.
pub const LABELS_MOST: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    MassUnsupported,
    BadPrompt,
    BadLabels,
}

impl Refusal {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Refusal::MassUnsupported => "MassUnsupported",
            Refusal::BadPrompt => "BadPrompt",
            Refusal::BadLabels => "BadLabels",
        }
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Refusal {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    BadRow,
    BadHeadRow,
    UnexpectedTensor,
    Io,
    BadSafetensors,
    Refusal(Refusal),
    /// The runner's failure (`anyerror` upstream); the lane port forwards its message.
    Engine(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadRow => f.write_str("BadRow"),
            Error::BadHeadRow => f.write_str("BadHeadRow"),
            Error::UnexpectedTensor => f.write_str("UnexpectedTensor"),
            Error::Io => f.write_str("Io"),
            Error::BadSafetensors => f.write_str("BadSafetensors"),
            Error::Refusal(r) => r.fmt(f),
            Error::Engine(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for Error {}

impl From<names::Error> for Error {
    fn from(e: names::Error) -> Self {
        match e {
            names::Error::UnexpectedTensor => Error::UnexpectedTensor,
            names::Error::Io => Error::Io,
            names::Error::BadSafetensors => Error::BadSafetensors,
        }
    }
}

/// A refusal's reason as a client reads it.
///
/// Upstream: `score.zig  pub fn problemOf`.
#[must_use]
pub fn problem_of(err: Refusal) -> &'static str {
    match err {
        Refusal::MassUnsupported => "this engine gives no vocabulary mass",
        Refusal::BadPrompt => "a prompt is empty, holds a token outside the vocabulary, or does not fit the window",
        Refusal::BadLabels => "a branch's label count, or a label, does not fit the score head",
    }
}

/// Head rows read so far, by token id, as fp32 host rows.
#[derive(Clone, Debug)]
pub struct Heads {
    pub rows: HashMap<u32, Vec<f32>>,
    pub dir: std::path::PathBuf,
    pub key: String,
    pub hidden: usize,
    pub count: usize,
    pub reads: usize,
}

impl Heads {
    #[must_use]
    pub fn of(m_spec_hidden: usize, vocab: usize, key: &str, dir: &Path) -> Heads {
        Heads {
            rows: HashMap::new(),
            dir: dir.to_path_buf(),
            key: key.to_string(),
            hidden: m_spec_hidden,
            count: vocab,
            reads: 0,
        }
    }

    /// Row `id`, read once from the checkpoint.
    ///
    /// Upstream: `score.zig  pub fn row`.
    pub fn row(&mut self, id: u32) -> Result<&[f32], Error> {
        if !self.rows.contains_key(&id) {
            let r = names::read_rows(&self.dir, &self.key, &[id])?;
            self.reads += 1;
            if r.len() != self.hidden {
                return Err(Error::BadHeadRow);
            }
            self.rows.insert(id, r);
        }
        Ok(self.rows.get(&id).unwrap())
    }
}

/// A call's checks before any GPU work: a bad call fails, it never reads out of bounds.
///
/// Upstream: `score.zig  pub fn check`.
pub fn check(
    prompt: &[u32],
    labels: &[u32],
    logits: &[f64],
    mass: bool,
    window: usize,
    vocab: usize,
    head_rows: usize,
) -> Result<(), Refusal> {
    if mass {
        return Err(Refusal::MassUnsupported);
    }
    if prompt.is_empty() || prompt.len() > window {
        return Err(Refusal::BadPrompt);
    }
    if prompt.iter().any(|&id| id as usize >= vocab) {
        return Err(Refusal::BadPrompt);
    }
    if labels.is_empty() || labels.len() > LABELS_MOST || logits.len() != labels.len() {
        return Err(Refusal::BadLabels);
    }
    if labels.iter().any(|&id| id as usize >= head_rows) {
        return Err(Refusal::BadLabels);
    }
    Ok(())
}

/// A decision's checks before any GPU work.
///
/// Upstream: `score.zig  pub fn checkDecision`.
#[allow(clippy::too_many_arguments)]
pub fn check_decision(
    trunk: &[u32],
    branches: &[&[u32]],
    counts: &[usize],
    labels: &[u32],
    logits: &[f64],
    window: usize,
    vocab: usize,
    head_rows: usize,
) -> Result<(), Refusal> {
    if branches.is_empty() || counts.len() != branches.len() {
        return Err(Refusal::BadLabels);
    }
    if trunk.iter().any(|&id| id as usize >= vocab) {
        return Err(Refusal::BadPrompt);
    }
    let mut total = 0usize;
    for (b, &n) in branches.iter().zip(counts) {
        if b.is_empty() || trunk.len() + b.len() > window {
            return Err(Refusal::BadPrompt);
        }
        if b.iter().any(|&id| id as usize >= vocab) {
            return Err(Refusal::BadPrompt);
        }
        if n == 0 || n > LABELS_MOST {
            return Err(Refusal::BadLabels);
        }
        total += n;
    }
    if total != labels.len() || logits.len() != labels.len() {
        return Err(Refusal::BadLabels);
    }
    if labels.iter().any(|&id| id as usize >= head_rows) {
        return Err(Refusal::BadLabels);
    }
    Ok(())
}

/// Each run's end (past its last length), in order.
///
/// Upstream: `score.zig  pub fn pack`.
pub fn pack(
    lengths: &[usize],
    base: usize,
    window: usize,
    most: usize,
) -> Result<Vec<usize>, Refusal> {
    let mut ends = Vec::new();
    let mut tokens = 0usize;
    let mut count = 0usize;
    for (i, &n) in lengths.iter().enumerate() {
        if n == 0 || base + n > window {
            return Err(Refusal::BadPrompt);
        }
        if count > 0 && (base + tokens + n > window || count == most) {
            ends.push(i);
            tokens = 0;
            count = 0;
        }
        tokens += n;
        count += 1;
    }
    if count > 0 {
        ends.push(lengths.len());
    }
    Ok(ends)
}

/// A runner for `decidePacked` (`run`, `hidden`).
pub trait Runner {
    fn hidden(&self) -> usize;
    fn run(&mut self, tokens: &[u32], trunk: u32, ends: &[u32], rows: &mut [f32]) -> Result<(), Error>;
}

/// A head row source for `labelLogits`.
pub trait RowSource {
    fn hidden(&self) -> usize;
    fn row(&mut self, id: u32) -> Result<Vec<f32>, Error>;
}

impl RowSource for Heads {
    fn hidden(&self) -> usize {
        self.hidden
    }
    fn row(&mut self, id: u32) -> Result<Vec<f32>, Error> {
        Heads::row(self, id).map(<[f32]>::to_vec)
    }
}

/// A checked decision through `runner` (`run`, `hidden`).
///
/// Upstream: `score.zig  pub fn decidePacked`.
#[allow(clippy::too_many_arguments)]
pub fn decide_packed<R: Runner, H: RowSource>(
    runner: &mut R,
    heads: &mut H,
    trunk: &[u32],
    branches: &[&[u32]],
    counts: &[usize],
    labels: &[u32],
    logits: &mut [f64],
    window: usize,
    most: usize,
) -> Result<(), Error> {
    let lengths: Vec<usize> = branches.iter().map(|b| b.len()).collect();
    let runs = pack(&lengths, trunk.len(), window, most).map_err(Error::Refusal)?;
    let mut first = 0usize;
    let mut at = 0usize;
    for end in runs {
        let mut tokens: Vec<u32> = trunk.to_vec();
        let mut ends = Vec::with_capacity(end - first);
        for b in &branches[first..end] {
            tokens.extend_from_slice(b);
            ends.push(tokens.len() as u32);
        }
        let mut rows = vec![0.0f32; (end - first) * runner.hidden()];
        runner.run(&tokens, trunk.len() as u32, &ends, &mut rows)?;
        for (i, &n) in counts[first..end].iter().enumerate() {
            let h = runner.hidden();
            label_logits(
                heads,
                &rows[i * h..][..h],
                &labels[at..][..n],
                &mut logits[at..][..n],
            )?;
            at += n;
        }
        first = end;
    }
    Ok(())
}

/// Each label's logit from the last row: sum in f64.
///
/// Upstream: `score.zig  pub fn labelLogits`.
pub fn label_logits<H: RowSource>(
    heads: &mut H,
    row: &[f32],
    labels: &[u32],
    out: &mut [f64],
) -> Result<(), Error> {
    if row.len() != heads.hidden() {
        return Err(Error::BadRow);
    }
    for (&id, x) in labels.iter().zip(out.iter_mut()) {
        let head = heads.row(id)?;
        let mut s = 0.0f64;
        for (v, w) in row.iter().zip(head.iter()) {
            s += f64::from(*v) * f64::from(*w);
        }
        *x = s;
    }
    Ok(())
}
