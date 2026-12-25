//! Generation stop metadata, kept separate from the architecture's single
//! eos_token_id.
//!
//! Port of `zig/src/families/gpt_oss/generation.zig` (44 lines).

use crate::config::{bad, uint, Error, Why};
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Generation {
    pub bos: u32,
    pub pad: u32,
    pub sample: bool,
    pub eos: [u32; 8],
    pub eos_n: usize,
}

impl Generation {
    #[must_use]
    pub fn stops(&self, id: u32) -> bool {
        self.eos[..self.eos_n].contains(&id)
    }
}

/// Upstream: `generation.zig:16  pub fn parse`.
///
/// # Errors
/// [`Error::BadGptOssConfig`] naming the refused field in `why`.
pub fn parse(bytes: &[u8], vocab: u32, why: &mut Why) -> Result<Generation, Error> {
    let doc: Value = serde_json::from_slice(bytes).map_err(|_| bad(why, "generation_config.json"))?;
    let o = doc
        .as_object()
        .ok_or_else(|| bad(why, "generation_config.json"))?;
    let bos = uint(o, "bos_token_id", why)?;
    if bos >= vocab {
        return Err(bad(why, "bos_token_id"));
    }
    let pad = uint(o, "pad_token_id", why)?;
    if pad >= vocab {
        return Err(bad(why, "pad_token_id"));
    }
    let sample = o
        .get("do_sample")
        .ok_or_else(|| bad(why, "do_sample"))?
        .as_bool()
        .ok_or_else(|| bad(why, "do_sample"))?;
    let mut out = Generation {
        bos,
        pad,
        sample,
        eos: [0; 8],
        eos_n: 0,
    };
    let eos = o
        .get("eos_token_id")
        .ok_or_else(|| bad(why, "eos_token_id"))?;
    let values: Vec<Value> = if let Some(items) = eos.as_array() {
        items.clone()
    } else {
        vec![eos.clone()]
    };
    if values.is_empty() || values.len() > out.eos.len() {
        return Err(bad(why, "eos_token_id"));
    }
    for v in values {
        let id = v
            .as_i64()
            .filter(|&n| n >= 0 && n < i64::from(vocab))
            .ok_or_else(|| bad(why, "eos_token_id"))? as u32;
        if out.stops(id) {
            return Err(bad(why, "eos_token_id"));
        }
        out.eos[out.eos_n] = id;
        out.eos_n += 1;
    }
    Ok(out)
}
