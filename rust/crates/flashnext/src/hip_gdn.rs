//! A verify window's DeltaNet without a snapshot a row: the plan's host
//! layout and address geometry.
//!
//! Host subset of `zig/src/families/flashnext/hip/gdn_replay.zig` (400 lines):
//! `window_rows`, `supported`, `Layout` (`of`, `desc`, `start`, `total`),
//! `Plan` geometry (`bytes`, `kept_of`, `samples_of`, `keep_words`, host
//! constructor) and `slots_bytes`, with all three upstream host tests. Device
//! allocation, `fill`/`send`/`keep` launches and `linear` stay device gaps.

use crate::hip_cache::MAX_WINDOW;
use crate::hip_model::Dims;

/// Rows one window holds at most: the pending token and its drafts
/// (`gdn_replay.zig:13  pub const window_rows`).
pub const WINDOW_ROWS: usize = MAX_WINDOW;

/// Slots a window's plan runs: the window, then an empty slot that stops its
/// wave writing the state back (`gdn_replay.zig:19  const slots`).
pub const SLOTS: usize = 2;

/// Why a window plan was refused (`gdn_replay.zig:90  error.UnsupportedPlan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    UnsupportedPlan,
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnsupportedPlan")
    }
}

impl std::error::Error for PlanError {}

/// Whether this model's shapes are the plan kernels': key dim 128, eight
/// value rows a wave, gated heads (`gdn_replay.zig:22  pub fn supported`).
#[must_use]
pub fn supported(d: &Dims, layers: usize) -> bool {
    d.key_dim == 128
        && d.value_dim % 8 == 0
        && d.key_heads >= 1
        && d.value_heads % d.key_heads == 0
        && (1..=8).contains(&d.conv)
        && layers > 0
}

/// The plan's words in four-byte units: a slot's first row, its rows, its
/// kept rows, its descriptor pointer (`gdn_replay.zig:30  pub const Layout`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub first: usize,
    pub count: usize,
    pub keep: usize,
    pub ptr: usize,
    pub snaps: usize,
    pub words: usize,
}

impl Layout {
    #[must_use]
    pub fn of(layers: usize) -> Layout {
        let first = 0;
        let count = SLOTS;
        let keep = 2 * SLOTS;
        // eight-byte pointers start on an even word
        let ptr = align_forward(3 * SLOTS, 4);
        let snaps = ptr + 2 * SLOTS;
        let words = snaps + 4 * layers;
        Layout {
            first,
            count,
            keep,
            ptr,
            snaps,
            words,
        }
    }

    /// Words a slot's descriptor takes: cached positions, the last kept final
    /// row, two addresses a layer (`gdn_replay.zig:50  pub fn desc`).
    #[must_use]
    pub fn desc(layers: usize) -> usize {
        2 * (2 + 2 * layers)
    }

    /// Where the descriptors start (eight-byte aligned)
    /// (`gdn_replay.zig:55  fn start`).
    fn start(layers: usize) -> usize {
        align_forward(Layout::of(layers).words, 2)
    }

    /// Every word of the plan: its control words, then a descriptor a slot
    /// (`gdn_replay.zig:60  pub fn total`).
    #[must_use]
    pub fn total(layers: usize) -> usize {
        Layout::start(layers) + SLOTS * Layout::desc(layers)
    }
}

fn align_forward(x: usize, to: usize) -> usize {
    let rem = x % to;
    if rem == 0 { x } else { x + (to - rem) }
}

/// A layer's k, v, gate and beta over the window's rows, section-major
/// (`gdn_replay.zig:149  pub fn keptOf`'s return).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kept {
    pub k: u64,
    pub v: u64,
    pub gate: u64,
    pub beta: u64,
}

/// One stream's window plan geometry: the round's words, descriptors and the
/// rows its keep reads again (`gdn_replay.zig:65  pub const Plan`, host
/// fields); `fill` (host-side control/descriptor writes, `gdn_replay.zig:171`)
/// is also not ported yet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub layers: usize,
    /// Rows the buffers hold at most: a window.
    pub room: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv: usize,
    pub channels: usize,
    pub kept_stride: usize,
    pub samples_stride: usize,
    /// Device addresses of the kept rows, samples, plan words and kept
    /// control words (`gdn_replay.zig:80-87`; 0 when not mapped).
    pub kept: u64,
    pub samples: u64,
    pub dev: u64,
    /// Rows the window last ran.
    pub rows: usize,
}

impl Plan {
    /// A plan's host geometry for `dims`, refusing shapes the plan kernels do
    /// not take (`gdn_replay.zig:89  pub fn init`'s check and field setup;
    /// device buffer allocation stays on the HIP engine).
    ///
    /// # Errors
    /// [`PlanError::UnsupportedPlan`] for unsupported shapes.
    pub fn geometry(dims: &Dims) -> Result<Plan, PlanError> {
        if !supported(dims, dims.layers) {
            return Err(PlanError::UnsupportedPlan);
        }
        let width = dims.key_heads * dims.key_dim
            + dims.value_heads * dims.value_dim
            + 2 * dims.value_heads;
        Ok(Plan {
            layers: dims.layers,
            room: WINDOW_ROWS,
            key_heads: dims.key_heads,
            value_heads: dims.value_heads,
            key_dim: dims.key_dim,
            value_dim: dims.value_dim,
            conv: dims.conv,
            channels: dims.conv_width(),
            kept_stride: 4 * WINDOW_ROWS * width,
            samples_stride: 4 * WINDOW_ROWS * dims.conv_width(),
            kept: 0,
            samples: 0,
            dev: 0,
            rows: 0,
        })
    }

    /// Device bytes a stream's plan takes, whether or not one is made
    /// (`gdn_replay.zig:128  pub fn bytes`).
    #[must_use]
    pub fn bytes(dims: &Dims) -> usize {
        let width = dims.key_heads * dims.key_dim
            + dims.value_heads * dims.value_dim
            + 2 * dims.value_heads;
        let words = 4 * Layout::total(dims.layers);
        words
            + 4 * WINDOW_ROWS * width * dims.layers
            + 4 * WINDOW_ROWS * dims.conv_width() * dims.layers
    }

    /// Device bytes the slots take (`gdn_replay.zig:269  Slots.bytes`).
    #[must_use]
    pub fn slots_bytes(dims: &Dims, streams: usize) -> usize {
        Plan::bytes(dims) * streams.max(1)
    }

    #[must_use]
    pub fn layout(&self) -> Layout {
        Layout::of(self.layers)
    }

    /// Linear layer `layer`'s section-major k, v, gate and beta over the
    /// window's row `at` (`gdn_replay.zig:149  pub fn keptOf`).
    #[must_use]
    pub fn kept_of(&self, layer: usize, at: usize) -> Kept {
        let kw = self.key_heads * self.key_dim;
        let vw = self.value_heads * self.value_dim;
        let rows = self.rows;
        let base = self.kept + (layer * self.kept_stride) as u64;
        let k = base + (4 * at * kw) as u64;
        let v = base + (4 * rows * kw + 4 * at * vw) as u64;
        let gate = base + (4 * rows * (kw + vw) + 4 * at * self.value_heads) as u64;
        Kept {
            k,
            v,
            gate,
            beta: gate + (4 * rows * self.value_heads) as u64,
        }
    }

    /// The conv samples of layer `layer` (the window's `channels` a row)
    /// (`gdn_replay.zig:161  pub fn samplesOf`).
    #[must_use]
    pub fn samples_of(&self, layer: usize) -> u64 {
        self.samples + (layer * self.samples_stride) as u64
    }

    /// The kept rows a round and a keep read (`gdn_replay.zig:166  pub fn keepWords`).
    #[must_use]
    pub fn keep_words(&self) -> u64 {
        self.dev + 4 * self.layout().keep as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;

    const FIXTURE: &[u8] = include_bytes!("../fixtures/config.json");

    /// Mirrors `gdn_replay.zig:346` test "the words keep every slot's arrays
    /// and put the pointers on even words".
    #[test]
    fn layout_keeps_slots_and_even_pointer_words() {
        let l = Layout::of(48);
        assert!(l.ptr % 2 == 0);
        assert_eq!(l.snaps, l.ptr + 2 * SLOTS);
        assert_eq!(l.words, l.snaps + 4 * 48);
        assert!(Layout::start(48) % 2 == 0);
        assert_eq!(Layout::desc(48), 2 * (2 + 2 * 48));
        assert_eq!(Layout::start(48) + SLOTS * Layout::desc(48), Layout::total(48));
    }

    /// Mirrors `gdn_replay.zig:356` test "the plan path is the default: Flash
    /// Next's shapes take it, the shapes its kernels cannot take stay per-row".
    #[test]
    fn supported_accepts_flashnext_shapes_and_refuses_others() {
        let c = config::parse(FIXTURE).unwrap();
        let d = Dims::of(&c, 1).unwrap();
        assert_eq!(16, d.key_heads);
        assert_eq!(48, d.value_heads);
        assert_eq!(4, d.conv);
        // the shapes the plan kernels are: no variable asks for it
        assert!(supported(&d, 48));
        // every other shape keeps the per-row snapshots
        let mut narrow = d;
        narrow.key_dim = 64;
        assert!(!supported(&narrow, 48));
        let mut odd = d;
        odd.value_dim = 100;
        assert!(!supported(&odd, 48));
        odd = d;
        odd.value_heads = 50;
        assert!(!supported(&odd, 48));
        let mut long = d;
        long.conv = 9;
        assert!(!supported(&long, 48));
        assert!(!supported(&d, 0));
    }

    /// Mirrors `gdn_replay.zig:381` test "one layer's kept sections sit one
    /// after another over the window's rows".
    #[test]
    fn kept_sections_sit_after_one_another_over_window_rows() {
        let kw = 16 * 128;
        let vw = 48 * 128;
        let vh = 48;
        let rows = 4usize;
        let p = Plan {
            layers: 48,
            room: WINDOW_ROWS,
            key_heads: 16,
            value_heads: vh,
            key_dim: 128,
            value_dim: 128,
            conv: 4,
            channels: 0,
            kept_stride: 4 * WINDOW_ROWS * (kw + vw + 2 * vh),
            samples_stride: 0,
            kept: 0x1000,
            samples: 0,
            dev: 0,
            rows,
        };
        let first = p.kept_of(0, 0);
        let second = p.kept_of(0, 1);
        assert_eq!(first.k + (4 * kw) as u64, second.k);
        assert_eq!(first.k, first.v - (4 * rows * kw) as u64);
        assert_eq!(first.v, first.gate - (4 * rows * vw) as u64);
        assert_eq!(first.beta, first.gate + (4 * rows * vh) as u64);
    }

    /// Port-added: host geometry derives the plan strides and byte counts for
    /// the fixture dims and refuses unsupported shapes.
    #[test]
    fn geometry_and_bytes_follow_fixture_dims() {
        let c = config::parse(FIXTURE).unwrap();
        let d = Dims::of(&c, 1).unwrap();
        let p = Plan::geometry(&d).unwrap();
        assert_eq!(WINDOW_ROWS, p.room);
        assert_eq!(d.layers, p.layers);
        assert_eq!(d.conv_width(), p.channels);
        let width = d.key_heads * d.key_dim + d.value_heads * d.value_dim + 2 * d.value_heads;
        assert_eq!(4 * WINDOW_ROWS * width, p.kept_stride);
        assert_eq!(4 * WINDOW_ROWS * d.conv_width(), p.samples_stride);
        assert_eq!(
            4 * Layout::total(d.layers)
                + 4 * WINDOW_ROWS * width * d.layers
                + 4 * WINDOW_ROWS * d.conv_width() * d.layers,
            Plan::bytes(&d)
        );
        assert_eq!(Plan::bytes(&d), Plan::slots_bytes(&d, 1));
        assert_eq!(Plan::bytes(&d) * 3, Plan::slots_bytes(&d, 3));
        // section strides advance per layer and the samples start after each layer's stride
        let mut p = p;
        p.kept = 0x1000;
        p.samples = 0x2000;
        p.rows = 2;
        assert_eq!(0x1000 + p.kept_stride as u64, p.kept_of(1, 0).k);
        assert_eq!(0x2000 + 2 * p.samples_stride as u64, p.samples_of(2));
        let mut bad = d;
        bad.key_dim = 64;
        assert_eq!(Err(PlanError::UnsupportedPlan), Plan::geometry(&bad));
    }
}
