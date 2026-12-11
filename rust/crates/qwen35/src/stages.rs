//! Staged references (off unless asked for): a qwen3_5 forward's stages in
//! one bf16 layout, for qwen36_stage_ref.py.
//!
//! Port of `zig/src/families/qwen3_5/stages.zig` (346 lines). Upstream's
//! allocation-failure enumeration walk is not reproduced: Rust cannot inject
//! allocation failure through a test allocator (recorded in the map).

use std::path::Path;

/// The refusals of the staging model (upstream's error set).
#[derive(Debug)]
pub enum StageError {
    BadStageLayer,
    StagesNeedOneStream,
    StagesNeedChain,
    StagesNeedHead,
    BadStageShape,
    DuplicateStage,
    IncompleteStages,
    /// The device hook's own refusal.
    Device(String),
    Io(std::io::Error),
    Json(serde_json::Error),
}

impl std::fmt::Display for StageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StageError::BadStageLayer => f.write_str("BadStageLayer"),
            StageError::StagesNeedOneStream => f.write_str("StagesNeedOneStream"),
            StageError::StagesNeedChain => f.write_str("StagesNeedChain"),
            StageError::StagesNeedHead => f.write_str("StagesNeedHead"),
            StageError::BadStageShape => f.write_str("BadStageShape"),
            StageError::DuplicateStage => f.write_str("DuplicateStage"),
            StageError::IncompleteStages => f.write_str("IncompleteStages"),
            StageError::Device(e) => f.write_str(e),
            StageError::Io(e) => e.fmt(f),
            StageError::Json(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for StageError {}

impl From<std::io::Error> for StageError {
    fn from(e: std::io::Error) -> Self {
        StageError::Io(e)
    }
}

impl From<serde_json::Error> for StageError {
    fn from(e: serde_json::Error) -> Self {
        StageError::Json(e)
    }
}

/// The residual stream after the embedding, after each layer's mixer and its
/// MLP, then the final norm and the head (stages.zig:5 Point).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Point {
    Embed,
    Mixer(usize),
    Block(usize),
    Final,
    Logits,
}

impl Point {
    /// The point's plane among [`count`] (stages.zig:13 index).
    ///
    /// # Errors
    /// [`StageError::BadStageLayer`] for a layer past the model's.
    pub fn index(self, layers: usize) -> Result<usize, StageError> {
        match self {
            Point::Embed => Ok(0),
            Point::Mixer(l) => {
                if l < layers {
                    Ok(1 + 2 * l)
                } else {
                    Err(StageError::BadStageLayer)
                }
            }
            Point::Block(l) => {
                if l < layers {
                    Ok(2 + 2 * l)
                } else {
                    Err(StageError::BadStageLayer)
                }
            }
            Point::Final => Ok(1 + 2 * layers),
            Point::Logits => Ok(2 + 2 * layers),
        }
    }

    /// The file stem: `embed`, `l07.mixer`, `l07.block`, `final`, `logits`
    /// (stages.zig:24 name).
    pub fn name(self) -> String {
        match self {
            Point::Embed => "embed".to_owned(),
            Point::Mixer(l) => format!("l{l:02}.mixer"),
            Point::Block(l) => format!("l{l:02}.block"),
            Point::Final => "final".to_owned(),
            Point::Logits => "logits".to_owned(),
        }
    }
}

/// The planes a `layers`-deep model stages (stages.zig:35 count).
pub fn count(layers: usize) -> usize {
    3 + 2 * layers
}

/// The point at plane `i`, the inverse of [`Point::index`] (stages.zig:40).
///
/// # Errors
/// [`StageError::BadStageLayer`] past the count.
pub fn point(i: usize, layers: usize) -> Result<Point, StageError> {
    if i >= count(layers) {
        return Err(StageError::BadStageLayer);
    }
    if i == 0 {
        return Ok(Point::Embed);
    }
    if i == 1 + 2 * layers {
        return Ok(Point::Final);
    }
    if i == 2 + 2 * layers {
        return Ok(Point::Logits);
    }
    Ok(if i % 2 == 1 {
        Point::Mixer((i - 1) / 2)
    } else {
        Point::Block((i - 2) / 2)
    })
}

/// What an engine may record: one stream's chain of rows with its final norm
/// and head (stages.zig:49 admit).
///
/// # Errors
/// The first condition that fails.
pub fn admit(streams: usize, chain: bool, head: bool) -> Result<(), StageError> {
    if streams != 1 {
        return Err(StageError::StagesNeedOneStream);
    }
    if !chain {
        return Err(StageError::StagesNeedChain);
    }
    if !head {
        return Err(StageError::StagesNeedHead);
    }
    Ok(())
}

/// Whether every row's parent is the row before it (stages.zig:56 isChain).
pub fn is_chain(parents: &[i32]) -> bool {
    parents
        .iter()
        .enumerate()
        .all(|(row, parent)| *parent == row as i32 - 1)
}

/// A device engine's stage hook (stages.zig:62 DeviceHook).
pub trait DeviceHook {
    fn hook(&mut self, at: Point, ptr: u64, rows: usize) -> Result<(), StageError>;
}

/// The most planes a round holds (stages.zig:75).
pub const MAX_PLANES: usize = 256;

/// One round's planes in an engine's buffer (stages.zig:68 Round).
pub struct Round<'a> {
    recorder: &'a mut Recorder,
    capacity: u32,
    logit_capacity: u32,
    /// Each plane's rows this round; a stream plane left at 0 was never
    /// recorded.
    rows: [u32; MAX_PLANES],
}

impl<'a> Round<'a> {
    /// A round over `recorder` with the two capacities (stages.zig:77 init).
    ///
    /// # Errors
    /// [`StageError::BadStageShape`] for a zero capacity or more planes than
    /// fit.
    pub fn init(
        recorder: &'a mut Recorder,
        capacity: u32,
        logit_capacity: u32,
    ) -> Result<Round<'a>, StageError> {
        if capacity == 0 || logit_capacity == 0 || count(recorder.layers) > MAX_PLANES {
            return Err(StageError::BadStageShape);
        }
        Ok(Round {
            recorder,
            capacity,
            logit_capacity,
            rows: [0; MAX_PLANES],
        })
    }

    /// The buffer's bytes: every plane at its capacity (stages.zig:83 bytes).
    pub fn bytes(&self) -> usize {
        self.offset(Point::Logits) + self.logit_capacity as usize * self.recorder.vocab * 2
    }

    /// A plane's byte offset (stages.zig:87 offset).
    pub fn offset(&self, at: Point) -> usize {
        let i = at
            .index(self.recorder.layers)
            .expect("a plane of this model");
        i * self.capacity as usize * self.recorder.hidden * 2
    }

    /// Every plane's rows start unmarked (stages.zig:92 begin).
    pub fn begin(&mut self) {
        self.rows = [0; MAX_PLANES];
    }

    /// Claims `at`'s plane for `rows` rows (stages.zig:97 mark).
    ///
    /// # Errors
    /// [`StageError::BadStageShape`] for zero or too many rows,
    /// [`StageError::DuplicateStage`] if already claimed.
    pub fn mark(&mut self, at: Point, rows: usize) -> Result<(), StageError> {
        let i = at.index(self.recorder.layers)?;
        let cap = if at == Point::Logits {
            self.logit_capacity
        } else {
            self.capacity
        };
        if rows == 0 || rows > cap as usize {
            return Err(StageError::BadStageShape);
        }
        if self.rows[i] != 0 {
            return Err(StageError::DuplicateStage);
        }
        self.rows[i] = rows as u32;
        Ok(())
    }

    /// Hands the round in `base` to the recorder; its marks are spent either
    /// way (stages.zig:105 end).
    ///
    /// # Errors
    /// [`StageError::BadStageShape`] for a short buffer,
    /// [`StageError::IncompleteStages`] when a stream plane was not recorded.
    pub fn end(&mut self, base: &[u8], first: u32) -> Result<(), StageError> {
        let result = self.end_inner(base, first);
        self.rows = [0; MAX_PLANES];
        result
    }

    fn end_inner(&mut self, base: &[u8], first: u32) -> Result<(), StageError> {
        let n = count(self.recorder.layers);
        if base.len() < self.bytes() {
            return Err(StageError::BadStageShape);
        }
        let rows = self.rows[0];
        for i in 0..n {
            if point(i, self.recorder.layers)? != Point::Logits && self.rows[i] != rows {
                return Err(StageError::IncompleteStages);
            }
        }
        let mut views: Vec<&[u8]> = Vec::with_capacity(n);
        for i in 0..n {
            let at = point(i, self.recorder.layers)?;
            let start = self.offset(at);
            let len = self.rows[i] as usize * self.recorder.width(at) * 2;
            views.push(&base[start..start + len]);
        }
        let last = self.rows[n - 1];
        self.recorder.round(first, rows, last, &views)
    }
}

/// A run's stages on the host: bf16 rows per point and the cache position of
/// every row, in the order rounds ran (stages.zig:121 Recorder).
#[derive(Clone, Debug, Default)]
pub struct Recorder {
    pub layers: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub planes: Vec<Vec<u8>>,
    pub positions: Vec<u32>,
    pub logit_positions: Vec<u32>,
}

impl Recorder {
    /// A recorder for a non-empty geometry (stages.zig:130 init).
    ///
    /// # Errors
    /// [`StageError::BadStageShape`] for a zero dimension.
    pub fn init(layers: usize, hidden: usize, vocab: usize) -> Result<Recorder, StageError> {
        if layers == 0 || hidden == 0 || vocab == 0 {
            return Err(StageError::BadStageShape);
        }
        Ok(Recorder {
            layers,
            hidden,
            vocab,
            planes: vec![Vec::new(); count(layers)],
            positions: Vec::new(),
            logit_positions: Vec::new(),
        })
    }

    /// A point's row width (stages.zig:144 width).
    pub fn width(&self, p: Point) -> usize {
        if p == Point::Logits {
            self.vocab
        } else {
            self.hidden
        }
    }

    /// One round from cache position `first`, all or nothing; `logits` rows
    /// end at its last (0, 1 or `rows`) (stages.zig:149 round).
    ///
    /// # Errors
    /// [`StageError::BadStageShape`] for a bad count or a plane of another
    /// length.
    pub fn round(
        &mut self,
        first: u32,
        rows: u32,
        logits: u32,
        planes: &[&[u8]],
    ) -> Result<(), StageError> {
        if rows == 0
            || (logits != 0 && logits != 1 && logits != rows)
            || planes.len() != count(self.layers)
        {
            return Err(StageError::BadStageShape);
        }
        for (i, bytes) in planes.iter().enumerate() {
            let p = point(i, self.layers)?;
            let n = (if p == Point::Logits { logits } else { rows }) as usize;
            if bytes.len() != n * self.width(p) * 2 {
                return Err(StageError::BadStageShape);
            }
        }
        for (bytes, plane) in planes.iter().zip(self.planes.iter_mut()) {
            plane.extend_from_slice(bytes);
        }
        for row in 0..rows {
            self.positions.push(first + row);
        }
        for row in rows - logits..rows {
            self.logit_positions.push(first + row);
        }
        Ok(())
    }

    /// `dir/<name>.bf16` per point, row-major, and `index.json` with the
    /// shapes and every row's cache position (stages.zig:165 write).
    ///
    /// # Errors
    /// The layer's, the file's, or the JSON's refusal.
    pub fn write(&self, dir: &Path) -> Result<(), StageError> {
        std::fs::create_dir_all(dir)?;
        let mut entries = Vec::with_capacity(self.planes.len());
        for (i, plane) in self.planes.iter().enumerate() {
            let p = point(i, self.layers)?;
            let stem = p.name();
            std::fs::write(dir.join(format!("{stem}.bf16")), plane)?;
            let width = self.width(p);
            entries.push(serde_json::json!({
                "name": stem,
                "width": width,
                "rows": plane.len() / (width * 2),
            }));
        }
        let index = serde_json::json!({
            "version": 1,
            "dtype": "bf16",
            "layers": self.layers,
            "hidden": self.hidden,
            "vocab": self.vocab,
            "stages": entries,
            "positions": &self.positions,
            "logit_positions": &self.logit_positions,
        });
        std::fs::write(dir.join("index.json"), serde_json::to_vec(&index)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's first walk (stages.zig:196): planes and names cover every
    /// point once, in forward order.
    #[test]
    fn the_planes_and_names_cover_every_point_once() {
        for layers in [1usize, 2, 40] {
            for i in 0..count(layers) {
                assert_eq!(i, point(i, layers).unwrap().index(layers).unwrap());
            }
        }
        assert_eq!(Point::Mixer(7).name(), "l07.mixer");
        assert_eq!(Point::Block(39).name(), "l39.block");
        assert!(Point::Block(2).index(2).is_err());
        assert!(point(count(2), 2).is_err());
    }

    /// Upstream's second walk (stages.zig:207): `isChain` over every short
    /// parent list, and `admit`'s conditions.
    #[test]
    fn the_chain_and_admission_match_the_conditions() {
        let choices = [-2i32, -1, 0, 1, 2];
        let mut parents = [0i32; 3];
        for len in 0..4 {
            let total = choices.len().pow(len as u32);
            for code in 0..total {
                let mut c = code;
                for p in parents[..len].iter_mut() {
                    *p = choices[c % choices.len()];
                    c /= choices.len();
                }
                let chain = [-1i32, 0, 1];
                assert_eq!(chain[..len] == parents[..len], is_chain(&parents[..len]));
            }
            for streams in 0..3 {
                for chain in [false, true] {
                    for head in [false, true] {
                        let want = if streams != 1 {
                            Some(StageError::StagesNeedOneStream)
                        } else if !chain {
                            Some(StageError::StagesNeedChain)
                        } else if !head {
                            Some(StageError::StagesNeedHead)
                        } else {
                            None
                        };
                        match want {
                            Some(err) => {
                                let got = admit(streams, chain, head).unwrap_err();
                                assert_eq!(
                                    std::mem::discriminant(&err),
                                    std::mem::discriminant(&got)
                                );
                            }
                            None => admit(streams, chain, head).unwrap(),
                        }
                    }
                }
            }
        }
    }

    /// Upstream's fourth walk (stages.zig:330): a round's rows land on their
    /// positions and a short plane or odd head count is refused.
    #[test]
    fn a_rounds_rows_land_and_bad_planes_refuse() {
        let mut r = Recorder::init(1, 2, 3).unwrap();
        let row = [0u8; 4];
        let two = [0u8; 8];
        let logit = [0u8; 6];
        // a two-row prompt round with its last row's logits, then a step
        r.round(5, 2, 1, &[&two, &two, &two, &two, &logit]).unwrap();
        r.round(7, 1, 1, &[&row, &row, &row, &row, &logit]).unwrap();
        assert_eq!(r.positions, [5, 6, 7]);
        assert_eq!(r.logit_positions, [6, 7]);
        assert_eq!(r.planes[0].len(), 12);
        assert!(
            r.round(8, 1, 1, &[&row, &row, &row, &row[..2], &logit])
                .is_err()
        );
        assert!(r.round(8, 3, 2, &[&row, &row, &row, &row, &logit]).is_err());
        assert_eq!(r.positions.len(), 3);
    }
}
