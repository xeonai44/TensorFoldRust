//! A reference case from tools/zig/qwen3_asr_case.py: manifest.json and one
//! float32 or int32 file a stage.
//!
//! Port of `zig/src/families/qwen3_asr/case.zig` (140 lines).

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;

use crate::chunks::Attention;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stage {
    pub shape: Vec<usize>,
    pub int: bool,
}

impl Stage {
    /// Upstream: `case.zig:46  pub fn count`.
    #[must_use]
    pub fn count(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadCase,
    NoSuchStage,
    StageType,
    StageSize,
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadCase => "BadCase",
            Error::NoSuchStage => "NoSuchStage",
            Error::StageType => "StageType",
            Error::StageSize => "StageSize",
            Error::Io => "Io",
        })
    }
}

impl std::error::Error for Error {}

type Result<T> = std::result::Result<T, Error>;

pub struct Case {
    pub dir: std::path::PathBuf,
    pub stages: HashMap<String, Stage>,
    pub frames: usize,
    pub text: String,
    /// The tool's default; `--global-attention` cases say "global".
    pub attention: Attention,
}

impl Case {
    /// Upstream: `case.zig:16  pub fn open`.
    ///
    /// # Errors
    /// [`Error::BadCase`] for a malformed manifest, [`Error::Io`] when it cannot
    /// be read.
    pub fn open(dir: &Path) -> Result<Case> {
        let text = std::fs::read_to_string(dir.join("manifest.json")).map_err(|_| Error::Io)?;
        let doc: Value = serde_json::from_str(&text).map_err(|_| Error::BadCase)?;
        let doc = doc.as_object().ok_or(Error::BadCase)?;
        let st = doc
            .get("stages")
            .and_then(Value::as_object)
            .ok_or(Error::BadCase)?;
        let mut stages = HashMap::new();
        for (name, v) in st {
            let o = v.as_object().ok_or(Error::BadCase)?;
            let shape = o
                .get("shape")
                .and_then(Value::as_array)
                .ok_or(Error::BadCase)?;
            let kind = o.get("dtype").and_then(Value::as_str).ok_or(Error::BadCase)?;
            let mut dims = Vec::with_capacity(shape.len());
            for d in shape {
                let i = d.as_i64().ok_or(Error::BadCase)?;
                if i < 0 {
                    return Err(Error::BadCase);
                }
                dims.push(usize::try_from(i).map_err(|_| Error::BadCase)?);
            }
            stages.insert(
                name.clone(),
                Stage {
                    shape: dims,
                    int: kind == "i32",
                },
            );
        }
        let frames = match doc.get("frames") {
            Some(f) => {
                let i = f.as_i64().ok_or(Error::BadCase)?;
                if i < 0 {
                    return Err(Error::BadCase);
                }
                usize::try_from(i).map_err(|_| Error::BadCase)?
            }
            None => 0,
        };
        let text = match doc.get("text") {
            Some(t) => t.as_str().ok_or(Error::BadCase)?.to_string(),
            None => String::new(),
        };
        let attention = match doc.get("attention") {
            Some(a) => match a.as_str().ok_or(Error::BadCase)? {
                "windows" => Attention::Windows,
                "global" => Attention::Global,
                _ => return Err(Error::BadCase),
            },
            None => Attention::Windows,
        };
        Ok(Case {
            dir: dir.to_path_buf(),
            stages,
            frames,
            text,
            attention,
        })
    }

    fn bytes(&self, name: &str, want_int: bool) -> Result<(Stage, Vec<u8>)> {
        let s = self.stages.get(name).ok_or(Error::NoSuchStage)?;
        if s.int != want_int {
            return Err(Error::StageType);
        }
        let path = self.dir.join(format!("{name}.bin"));
        let raw = std::fs::read(path).map_err(|_| Error::Io)?;
        if raw.len() != 4 * s.count() {
            return Err(Error::StageSize);
        }
        Ok((s.clone(), raw))
    }

    /// Stage `name`'s float32 values.
    /// Upstream: `case.zig:67  pub fn floats`.
    ///
    /// # Errors
    /// [`Error::NoSuchStage`], [`Error::StageType`], [`Error::StageSize`], [`Error::Io`].
    pub fn floats(&self, name: &str) -> Result<Vec<f32>> {
        let (_, raw) = self.bytes(name, false)?;
        Ok(raw
            .chunks_exact(4)
            .map(|b| f32::from_bits(u32::from_le_bytes(b.try_into().expect("four"))))
            .collect())
    }

    /// Stage `name`'s int32 values as token ids.
    /// Upstream: `case.zig:76  pub fn ids`.
    ///
    /// # Errors
    /// [`Error::NoSuchStage`], [`Error::StageType`], [`Error::StageSize`], [`Error::Io`].
    pub fn ids(&self, name: &str) -> Result<Vec<u32>> {
        let (_, raw) = self.bytes(name, true)?;
        Ok(raw
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("four")))
            .collect())
    }
}

/// A supplied case's exit status on the ids: 0 when the prompt's and the greedy
/// ids are both the case's, else 1.
/// Upstream: `case.zig:86  pub fn idsStatus`.
#[must_use]
pub fn ids_status(
    want_prompt: &[u32],
    prompt: &[u32],
    want_greedy: &[u32],
    greedy: &[u32],
) -> u8 {
    if want_prompt == prompt && want_greedy == greedy {
        0
    } else {
        1
    }
}

/// How close `got` is to `want`: cosine, the worst absolute difference and its
/// place, the norm of `want`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Match {
    pub cosine: f64,
    pub worst: f64,
    pub at: usize,
    pub rms_want: f64,
    pub rms_diff: f64,
}

impl Match {
    /// Upstream: `case.zig:98  pub fn of`.
    #[must_use]
    pub fn of(got: &[f64], want: &[f32]) -> Match {
        let mut dot = 0f64;
        let mut gg = 0f64;
        let mut ww = 0f64;
        let mut dd = 0f64;
        let mut m = Match {
            cosine: 0.0,
            worst: 0.0,
            at: 0,
            rms_want: 0.0,
            rms_diff: 0.0,
        };
        for (i, (&g, &w64)) in got.iter().zip(want).enumerate() {
            let w = f64::from(w64);
            dot += g * w;
            gg += g * g;
            ww += w * w;
            let d = (g - w).abs();
            dd += d * d;
            if d > m.worst || d.is_nan() {
                m.worst = d;
                m.at = i;
            }
        }
        let n = got.len().max(1) as f64;
        m.cosine = if gg == 0.0 || ww == 0.0 {
            if gg == ww { 1.0 } else { 0.0 }
        } else {
            dot / (gg * ww).sqrt()
        };
        m.rms_want = (ww / n).sqrt();
        m.rms_diff = (dd / n).sqrt();
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors case.zig:124 "match: identical rows give cosine 1, a sign flip -1".
    #[test]
    fn match_identical_rows_give_cosine_one_and_a_sign_flip_minus_one() {
        let want = [1f32, -2.0, 3.0];
        let m = Match::of(&[1.0, -2.0, 3.0], &want);
        assert_eq!(m.worst, 0.0);
        assert!((m.cosine - 1.0).abs() < 1e-15);
        let flip = Match::of(&[-1.0, 2.0, -3.0], &want);
        assert!((flip.cosine + 1.0).abs() < 1e-15);
    }

    /// Mirrors case.zig:132 "ids status: equal ids exit 0; a planted prompt id, greedy
    /// token or short transcript exits 1".
    #[test]
    fn ids_status_equal_ids_exit_zero_and_planted_ids_exit_one() {
        let prompt = [151644u32, 8948, 151645];
        let greedy = [9707u32, 1879, 151645];
        assert_eq!(ids_status(&prompt, &prompt, &greedy, &greedy), 0);
        assert_eq!(
            ids_status(&prompt, &[151644, 8949, 151645], &greedy, &greedy),
            1
        );
        assert_eq!(
            ids_status(&prompt, &prompt, &greedy, &[9707, 1880, 151645]),
            1
        );
        assert_eq!(ids_status(&prompt, &prompt, &greedy, &greedy[..2]), 1);
        assert_eq!(ids_status(&prompt, &prompt, &greedy[..2], &greedy), 1);
    }
}
