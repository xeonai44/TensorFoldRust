//! Option types the block and forward options carry: the fused dense prefill
//! GEMM's choices, the x3gm v2 mode.
//!
//! Port of `zig/src/families/deepseek_v41/knob_types.zig` (105 lines).

use serde_json::Value;

use crate::kernels_shapes::pfd;

/// TF_DSV41_GM_V2: prefill's routed experts on x3gm v2; off: v1. The same
/// bits either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GmMode {
    Off,
    One,
    Split,
}

/// The SMs the dense prefill heuristic prices waves on, on every GPU (the
/// pick never changes a bit).
pub const PFD_SMS: usize = 48;

/// Why a PF_DENSE table or switch is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadTable,
    InvalidEnvironment,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadTable => "BadTable",
            Error::InvalidEnvironment => "InvalidEnvironment",
        })
    }
}

impl std::error::Error for Error {}

/// The fused dense prefill GEMM's choices (pfdense.pick): an override, the
/// JSON table, else the heuristic.
///
/// Upstream: `knob_types.zig:14  pub const PfDense`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PfDense {
    pub entries: Vec<Entry>,
    /// TF_DSV41_PF_DENSE_CFG: (id, group) for every shape.
    pub override_cfg: Option<[u32; 2]>,
}

/// One table row.
///
/// Upstream: `knob_types.zig:19  pub const Entry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub k: u32,
    pub n: u32,
    pub cfg: u32,
    pub group: u32,
    pub small: Option<u32>,
    pub small_rows: u32,
}

impl Default for Entry {
    fn default() -> Self {
        Entry {
            k: 0,
            n: 0,
            cfg: 0,
            group: 8,
            small: None,
            small_rows: 0,
        }
    }
}

impl Entry {
    /// Upstream: `knob_types.zig:19  Entry` defaults.
    #[must_use]
    pub fn new(k: u32, n: u32, cfg: u32) -> Entry {
        Entry {
            k,
            n,
            cfg,
            ..Entry::default()
        }
    }
}

impl PfDense {
    /// pfdense.why_not's shape and width rules (the codebook is mul1 for
    /// every dense group of our packs).
    ///
    /// Upstream: `knob_types.zig:23  PfDense.eligible`.
    #[must_use]
    pub fn eligible(k: i64, n: i64, k2: u32, lanes: bool) -> bool {
        let widths: &[u32] = if lanes { &[8, 10, 12] } else { &[8, 10, 12, 16] };
        if !widths.contains(&k2) {
            return false;
        }
        k > 0 && n > 0 && k % 128 == 0 && n % 128 == 0
    }

    /// (cfg, group) for an [m, k] @ [k, n] call: override, table, else
    /// heuristic (also when a stage does not divide K).
    ///
    /// Upstream: `knob_types.zig:30  PfDense.pick`.
    #[must_use]
    pub fn pick(&self, k: usize, n: usize, k2: u32, m: usize) -> [u32; 2] {
        let mut got = self.override_cfg;
        if got.is_none() {
            for e in &self.entries {
                if e.k as usize != k || e.n as usize != n {
                    continue;
                }
                let c = if e.small.is_some() && m <= e.small_rows as usize {
                    e.small.unwrap_or(e.cfg)
                } else {
                    e.cfg
                };
                got = Some([c, e.group]);
                break;
            }
        }
        if let Some(g) = got {
            if (g[0] as usize) < pfd::CFGS.len()
                && k % (16 * pfd::CFGS[g[0] as usize][3] as usize) == 0
            {
                return g;
            }
        }
        let [cfg, group] = pfd::heuristic(k, n, k2, m, PFD_SMS);
        [cfg as u32, group as u32]
    }

    /// pfdense._table_file: `{"K,N": {"cfg": id, "group": g, "small": id,
    /// "small_rows": r}}`.
    ///
    /// Upstream: `knob_types.zig:47  PfDense.parseTable`.
    ///
    /// # Errors
    /// [`Error::BadTable`] for a non-object document or any malformed row.
    pub fn parse_table(json: &str) -> Result<Vec<Entry>, Error> {
        let parsed: Value = serde_json::from_str(json).map_err(|_| Error::BadTable)?;
        let Some(map) = parsed.as_object() else {
            return Err(Error::BadTable);
        };
        let mut out = Vec::with_capacity(map.len());
        for (key, value) in map {
            let mut ks = key.split(',');
            let k = ks
                .next()
                .ok_or(Error::BadTable)?
                .trim_matches(' ')
                .parse::<u32>()
                .map_err(|_| Error::BadTable)?;
            let n = ks
                .next()
                .ok_or(Error::BadTable)?
                .trim_matches(' ')
                .parse::<u32>()
                .map_err(|_| Error::BadTable)?;
            if ks.next().is_some() {
                return Err(Error::BadTable);
            }
            let Some(o) = value.as_object() else {
                return Err(Error::BadTable);
            };
            let cfg = field(o, "cfg")?.ok_or(Error::BadTable)?;
            let group = field(o, "group")?.unwrap_or(8);
            let small = field(o, "small")?;
            let small_rows = field(o, "small_rows")?.unwrap_or(0);
            out.push(Entry {
                k,
                n,
                cfg,
                group,
                small,
                small_rows,
            });
        }
        Ok(out)
    }

    /// TF_DSV41_PF_DENSE_CFG's (id, group).
    ///
    /// Upstream: `knob_types.zig:70  PfDense.parseOverride`.
    ///
    /// # Errors
    /// [`Error::InvalidEnvironment`] when the pair is malformed.
    pub fn parse_override(raw: &str) -> Result<[u32; 2], Error> {
        tensorfold_core::environment_read::pair("TF_DSV41_PF_DENSE_CFG", Some(raw))
            .ok()
            .flatten()
            .ok_or(Error::InvalidEnvironment)
    }
}

fn field(
    o: &serde_json::Map<String, Value>,
    name: &str,
) -> Result<Option<u32>, Error> {
    let Some(v) = o.get(name) else {
        return Ok(None);
    };
    match v {
        Value::Number(n) => {
            let Some(x) = n.as_i64() else {
                return Err(Error::BadTable);
            };
            u32::try_from(x).map(Some).map_err(|_| Error::BadTable)
        }
        _ => Err(Error::BadTable),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_row_keeps_its_group_and_small_shape_defaults() {
        let entries =
            PfDense::parse_table(r#"{"4096,1024": {"cfg": 1, "group": 4, "small": 3, "small_rows": 512}, "1024, 7168": {"cfg": 7}}"#)
                .expect("table");
        assert_eq!(entries.len(), 2);
        assert_eq!(
            entries[0],
            Entry {
                k: 4096,
                n: 1024,
                cfg: 1,
                group: 4,
                small: Some(3),
                small_rows: 512
            }
        );
        assert_eq!(
            entries[1],
            Entry {
                k: 1024,
                n: 7168,
                cfg: 7,
                group: 8,
                small: None,
                small_rows: 0
            }
        );
    }

    #[test]
    fn a_malformed_table_key_or_field_is_refused() {
        assert_eq!(
            PfDense::parse_table(r#"{"4096": {"cfg": 1}}"#),
            Err(Error::BadTable)
        );
        assert_eq!(
            PfDense::parse_table(r#"{"4096,128": {"group": 1}}"#),
            Err(Error::BadTable)
        );
        assert_eq!(PfDense::parse_table("[]"), Err(Error::BadTable));
    }
}
