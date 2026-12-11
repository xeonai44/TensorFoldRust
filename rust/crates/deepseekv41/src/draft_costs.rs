//! The verify / DSpark cost table the depth prices with (Python
//! `depth.Costs`, calib.py's table shape and cache file).
//!
//! Port of `zig/src/families/deepseek_v41/draft/costs.zig` (177 lines).

/// The widest row-graph bucket (costs.zig:5).
pub const MAX_ROWS: usize = 64;
/// A slot's window at most (costs.zig:6).
pub const SLOT_ROWS: usize = 16;
/// The shared buckets calib.py times on several slots (costs.zig:7).
pub const WIDE: [u32; 4] = [24, 32, 48, 64];

/// The cost table's refusals (upstream's error set plus the JSON parse).
#[derive(Debug)]
pub enum Error {
    BadCosts,
    ImplausibleCosts,
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadCosts => f.write_str("BadCosts"),
            Error::ImplausibleCosts => f.write_str("ImplausibleCosts"),
            Error::Json(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

/// `verify[r - 1]`: ms of a window of `r` rows in total; `draft`: one DSpark
/// pass; `slot`: each further slot's ms (costs.zig:10 Costs).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Costs {
    pub verify: Vec<f64>,
    pub draft: f64,
    pub slot: f64,
}

impl Costs {
    /// A pass dearer than twice a whole 1-row round cannot be a measurement
    /// of one (costs.zig:20 plausible).
    pub fn plausible(&self) -> bool {
        if self.verify.is_empty()
            || !self.draft.is_finite()
            || !self.verify[0].is_finite()
            || self.verify[0] <= 0.0
        {
            return false;
        }
        self.draft >= 0.0 && self.draft <= 2.0 * self.verify[0]
    }

    /// A window of `rows` rows, clamped to the table (costs.zig:30 windowMs).
    pub fn window_ms(&self, rows: i64) -> f64 {
        let n = self.verify.len() as i64;
        self.verify[(rows.min(n).max(0) - 1).max(0) as usize]
    }

    /// A window of `rows` total rows; past the table on the line of its last
    /// two entries (costs.zig:36 rowsMs).
    pub fn rows_ms(&self, rows: i64) -> f64 {
        let v = &self.verify;
        let r = rows.max(1);
        if r <= v.len() as i64 {
            return v[(r - 1) as usize];
        }
        let slope = if v.len() >= 2 {
            (v[v.len() - 1] - v[v.len() - 2]).max(0.0)
        } else {
            0.0
        };
        v[v.len() - 1] + slope * (r - v.len() as i64) as f64
    }

    /// Microsecond ints `[draft, slot, verify...]`, round half to even
    /// (costs.zig:45 encode).
    pub fn encode(&self) -> Vec<i64> {
        let mut out = Vec::with_capacity(2 + self.verify.len());
        out.push(micro(self.draft));
        out.push(micro(self.slot));
        out.extend(self.verify.iter().map(|v| micro(*v)));
        out
    }

    /// The table from its microsecond ints (costs.zig:53 decode).
    ///
    /// # Errors
    /// [`Error::BadCosts`] for fewer than three ints.
    pub fn decode(ints: &[i64]) -> Result<Costs, Error> {
        if ints.len() < 3 {
            return Err(Error::BadCosts);
        }
        Ok(Costs {
            verify: ints[2..].iter().map(|x| *x as f64 / 1000.0).collect(),
            draft: ints[0] as f64 / 1000.0,
            slot: ints[1] as f64 / 1000.0,
        })
    }

    /// Python's cached calibration (`calib-<key>.json`: verify, draft,
    /// slot); at least 2 rows (costs.zig:61 parseJson).
    ///
    /// # Errors
    /// The JSON's, [`Error::BadCosts`] for a missing or short table, or
    /// [`Error::ImplausibleCosts`].
    pub fn parse_json(bytes: &[u8]) -> Result<Costs, Error> {
        let doc: serde_json::Value = serde_json::from_slice(bytes)?;
        let obj = doc.as_object().ok_or(Error::BadCosts)?;
        let verify = obj
            .get("verify")
            .and_then(|v| v.as_array())
            .ok_or(Error::BadCosts)?
            .iter()
            .map(|x| x.as_f64().ok_or(Error::BadCosts))
            .collect::<Result<Vec<f64>, _>>()?;
        let draft = obj
            .get("draft")
            .and_then(|v| v.as_f64())
            .ok_or(Error::BadCosts)?;
        let slot = obj.get("slot").and_then(|v| v.as_f64()).unwrap_or(0.0);
        if verify.len() < 2 {
            return Err(Error::BadCosts);
        }
        let c = Costs {
            verify,
            draft,
            slot,
        };
        if !c.plausible() {
            return Err(Error::ImplausibleCosts);
        }
        Ok(c)
    }
}

fn micro(v: f64) -> i64 {
    round_even(v * 1000.0).clamp(1, 1_000_000_000)
}

/// Python's `round()`: half to even (costs.zig:78 roundEven).
pub fn round_even(x: f64) -> i64 {
    let f = x.floor();
    let d = x - f;
    let mut r = f;
    if d > 0.5 || (d == 0.5 && f % 2.0 != 0.0) {
        r = f + 1.0;
    }
    r as i64
}

/// The round model before any measurement: ~37 ms + 5 ms a row, the pass
/// 5.6 ms (costs.zig:87 defaults).
pub fn defaults(rows: usize) -> Costs {
    Costs {
        verify: (0..rows).map(|r| 37.0 + 5.0 * (r + 1) as f64).collect(),
        draft: 5.6,
        slot: 0.0,
    }
}

/// Each value made non-decreasing by pooling adjacent violators, in place
/// (costs.zig:94 monotone).
pub fn monotone(times: &mut [f64]) {
    let mut blocks: Vec<(f64, f64)> = Vec::new();
    for x in times.iter() {
        blocks.push((*x, 1.0));
        while blocks.len() > 1 {
            let n = blocks.len();
            let b = blocks[n - 1];
            let a = &mut blocks[n - 2];
            let (av, bv) = (a.0 / a.1, b.0 / b.1);
            if av.is_nan() || av <= bv {
                break;
            }
            a.0 += b.0;
            a.1 += b.1;
            blocks.pop();
        }
    }
    let mut at = 0usize;
    for (sum, n) in blocks {
        for _ in 0..n as usize {
            times[at] = sum / n;
            at += 1;
        }
    }
}

/// One measured point: rows and ms (costs.zig:118 Point).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub rows: u32,
    pub ms: f64,
}

/// `table` (rows 1..=len) continued to the widest point, linear between them,
/// non-decreasing (costs.zig:121 extend).
pub fn extend(table: &[f64], points: &[Point]) -> Vec<f64> {
    let mut out: Vec<f64> = table.to_vec();
    if table.is_empty() {
        return out;
    }
    let mut x0: u32 = table.len() as u32;
    let mut y0 = table[table.len() - 1];
    for p in points {
        // ascending rows
        if p.rows <= x0 {
            continue;
        }
        for r in x0 + 1..=p.rows {
            out.push(y0 + (p.ms - y0) * f64::from(r - x0) / f64::from(p.rows - x0));
        }
        x0 = p.rows;
        y0 = p.ms;
    }
    for i in 1..out.len() {
        out[i] = out[i].max(out[i - 1]);
    }
    out
}

/// The table calib.py measures: rows 1..=16 each its own (monotone), the wide
/// buckets less the slot overhead, extended (costs.zig:142 measured).
pub fn measured(rows: &[f64], buckets: &[Point], draft: f64, slot: f64) -> Costs {
    let mut table = rows.to_vec();
    monotone(&mut table);
    let pts: Vec<Point> = buckets
        .iter()
        .map(|b| {
            let slots = f64::from(b.rows.div_ceil(SLOT_ROWS as u32));
            Point {
                rows: b.rows,
                ms: b.ms - slot * (slots - 1.0),
            }
        })
        .collect();
    Costs {
        verify: extend(&table, &pts),
        draft,
        slot,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's first walk (costs.zig:155): rows past the table follow its
    /// last line, and encode rounds like Python.
    #[test]
    fn rows_past_the_table_follow_its_line_and_encode_rounds() {
        let c = defaults(16);
        assert_eq!(c.window_ms(1), 42.0);
        assert_eq!(c.window_ms(99), 117.0);
        assert_eq!(c.rows_ms(18), 127.0);
        assert_eq!(round_even(2.5), 2);
        assert_eq!(round_even(3.5), 4);
        let ints = c.encode();
        let back = Costs::decode(&ints).unwrap();
        assert_eq!(c.verify, back.verify);
        assert_eq!(back.draft, 5.6);
    }

    /// Upstream's second walk (costs.zig:172): monotone pools a dip with the
    /// row before it.
    #[test]
    fn monotone_pools_a_dip() {
        let mut t = [1.0f64, 3.0, 2.0, 4.0];
        monotone(&mut t);
        assert_eq!(t, [1.0, 2.5, 2.5, 4.0]);
    }

    /// The JSON cache round-trips its three fields and refuses a short or implausible table
    /// (costs.zig:61).
    #[test]
    fn the_json_cache_round_trips_and_refuses() {
        let c = Costs::parse_json(br#"{"verify":[40.0,44.0],"draft":5.0,"extra":1}"#).unwrap();
        assert_eq!(
            (c.verify.clone(), c.draft, c.slot),
            (vec![40.0, 44.0], 5.0, 0.0)
        );
        assert!(matches!(
            Costs::parse_json(br#"{"verify":[40.0],"draft":5.0}"#),
            Err(Error::BadCosts)
        ));
        assert!(matches!(
            Costs::parse_json(br#"{"verify":[40.0,44.0],"draft":100.0}"#),
            Err(Error::ImplausibleCosts)
        ));
        assert!(matches!(
            Costs::parse_json(br#"{"verify":[40.0,44.0],"draft":"x"}"#),
            Err(Error::BadCosts)
        ));
        assert!(matches!(Costs::decode(&[1, 2]), Err(Error::BadCosts)));
        // the measured table is monotone and extended past its buckets
        let m = measured(&[30.0, 28.0], &[Point { rows: 4, ms: 60.0 }], 5.0, 2.0);
        assert!(m.verify.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(m.verify.len(), 4);
    }
}
