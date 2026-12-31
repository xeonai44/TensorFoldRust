//! Host arithmetic over real bytes: a stacked absorb leaves every stream's
//! caches byte-equal to its own absorb.
//!
//! Port of `zig/src/families/dflash/absorb_batch_test.zig` (3 walks). The
//! Zig `Cpu` vtable adapter becomes an [`Ops`] implementor owning its view
//! rows; the mix hash reuses core's `wyhash`.

use tensorfold_core::dflash_checkpoint::{DType, Linear, Tensor};
use tensorfold_core::wyhash::Wyhash;
use tensorfold_dflash::absorb_batch::{self, Span};
use tensorfold_dflash::config::Config;
use tensorfold_dflash::execution::{self, Absorb, Stacked};
use tensorfold_dflash::fixtures::{Store, TOY};
use tensorfold_dflash::operators::{
    self, Attention, BlockMask, Context, Conv, Head, Lattice, Mode, Norm, Ops, Preparation, Rotary,
    View,
};
use tensorfold_dflash::weights::Graph;

const MAX_STREAMS: usize = 4;
const LAYERS: usize = 5;

const C: Config = TOY;

struct Row {
    data: Vec<u16>,
}

struct Cpu {
    views: Vec<Row>,
    keys: Vec<Vec<Vec<u16>>>,
    values: Vec<Vec<Vec<u16>>>,
    fusion_reads: u32,
    leak: bool,
}

impl Cpu {
    fn init() -> Cpu {
        let rows = C.window as usize * C.kv_width() as usize;
        Cpu {
            views: Vec::new(),
            keys: vec![vec![vec![0u16; rows]; LAYERS]; MAX_STREAMS],
            values: vec![vec![vec![0u16; rows]; LAYERS]; MAX_STREAMS],
            fusion_reads: 0,
            leak: false,
        }
    }

    fn add(&mut self, rows: u32, width: u32) -> View {
        self.views.push(Row {
            data: vec![0u16; rows as usize * width as usize],
        });
        View {
            handle: self.views.len() as u64,
            rows,
            width,
            stride: width,
            dtype: DType::BF16,
        }
    }

    fn bytes(&self, v: View) -> &[u16] {
        &self.views[v.handle as usize - 1].data
    }

    fn special(x: u16) -> bool {
        x & 0x7f80 == 0x7f80
    }

    fn mix(seed: u64, x: u16, column: usize) -> u16 {
        if Self::special(x) {
            return x;
        }
        let h = Wyhash::hash(seed.wrapping_add(column as u64), &x.to_le_bytes());
        let out = h as u16;
        if Self::special(out) {
            out & 0xbfff
        } else {
            out
        }
    }

    fn map(&mut self, x: View, width: u32, seed: u64) -> View {
        let y = self.add(x.rows, width);
        let from = self.bytes(x).to_vec();
        let salt = if self.leak {
            seed.wrapping_add(u64::from(x.rows))
        } else {
            seed
        };
        let to = &mut self.views[y.handle as usize - 1].data;
        for r in 0..x.rows as usize {
            for col in 0..width as usize {
                to[r * width as usize + col] = Self::mix(
                    salt,
                    from[r * x.width as usize + col % x.width as usize],
                    col,
                );
            }
        }
        y
    }
}

fn not_in_absorb<T>() -> operators::Result<T> {
    Err(operators::Error::DraftOperatorShape)
}

impl Ops for Cpu {
    fn begin(&mut self) -> operators::Result<u64> {
        Ok(1)
    }

    fn release(&mut self, _frame: u64) {}

    fn project(
        &mut self,
        _frame: u64,
        x: View,
        weight: Tensor<'_>,
        _mode: Mode,
    ) -> operators::Result<View> {
        if weight.shape[1] == C.tap_width() as usize {
            self.fusion_reads += 1;
        }
        let width = weight.shape[0] as u32;
        let seed = weight.data.as_ptr() as usize as u64;
        Ok(self.map(x, width, seed))
    }

    fn norm(&mut self, _frame: u64, x: View, n: Norm<'_>) -> operators::Result<View> {
        let seed = n.weight.data.as_ptr() as usize as u64;
        Ok(self.map(x, x.width, seed))
    }

    fn embed(&mut self, _frame: u64, _weight: Linear<'_>, _ids: &[u32]) -> operators::Result<View> {
        not_in_absorb()
    }

    fn conv(&mut self, _frame: u64, _x: View, _p: Conv<'_>) -> operators::Result<View> {
        not_in_absorb()
    }

    fn rope(&mut self, _frame: u64, x: View, a: Rotary<'_>) -> operators::Result<View> {
        let y = self.add(x.rows, x.width);
        let from = self.bytes(x).to_vec();
        let to = &mut self.views[y.handle as usize - 1].data;
        for r in 0..x.rows as usize {
            for col in 0..x.width as usize {
                to[r * x.width as usize + col] =
                    Self::mix(a.positions[r], from[r * x.width as usize + col], col);
            }
        }
        Ok(y)
    }

    fn attention(&mut self, _frame: u64, _a: Attention<'_>) -> operators::Result<View> {
        not_in_absorb()
    }

    fn swiglu(&mut self, _frame: u64, _gate: View, _up: View) -> operators::Result<View> {
        not_in_absorb()
    }

    fn mask_rows(
        &mut self,
        _frame: u64,
        x: View,
        first: u32,
        rows: u32,
    ) -> operators::Result<View> {
        let y = self.add(rows, x.width);
        let from = self.bytes(x).to_vec();
        let width = x.width as usize;
        let to = &mut self.views[y.handle as usize - 1].data;
        let start = first as usize * width;
        to[..rows as usize * width].copy_from_slice(&from[start..start + rows as usize * width]);
        Ok(y)
    }

    fn head(&mut self, _frame: u64, _x: View) -> operators::Result<Head> {
        not_in_absorb()
    }

    fn lattice(
        &mut self,
        _frame: u64,
        _head: Head,
        _projected: View,
        _c: &Config,
    ) -> operators::Result<Lattice> {
        not_in_absorb()
    }

    fn lattices(
        &mut self,
        _frame: u64,
        _head: Head,
        _projected: View,
        _c: &Config,
        _block: u32,
        _out: &mut [Lattice],
    ) -> operators::Result<()> {
        not_in_absorb()
    }

    fn context_begin(&mut self, _p: Context) -> operators::Result<u64> {
        not_in_absorb()
    }

    fn context_append(
        &mut self,
        _frame: u64,
        _transaction: u64,
        _layer: u32,
        _keys: View,
        _values: View,
        _positions: &[u64],
    ) -> operators::Result<()> {
        not_in_absorb()
    }

    fn context_commit(
        &mut self,
        _transaction: u64,
        _frame: u64,
        _next: Context,
    ) -> operators::Result<()> {
        not_in_absorb()
    }

    fn context_stage(
        &mut self,
        _transaction: u64,
        _frame: u64,
        _next: Context,
    ) -> operators::Result<()> {
        not_in_absorb()
    }

    fn context_abort(&mut self, _transaction: u64) {}

    fn stream_append(
        &mut self,
        _frame: u64,
        stream: u32,
        layer: u32,
        keys: View,
        values: View,
        positions: &[u64],
    ) -> operators::Result<()> {
        let stream = stream as usize;
        let layer = layer as usize;
        let kw = keys.width as usize;
        let vw = values.width as usize;
        for (r, &p) in positions.iter().enumerate() {
            let slot = (p % u64::from(C.window)) as usize;
            let krow = self.views[keys.handle as usize - 1].data[r * kw..r * kw + kw].to_vec();
            let vrow = self.views[values.handle as usize - 1].data[r * vw..r * vw + vw].to_vec();
            self.keys[stream][layer][slot * kw..slot * kw + kw].copy_from_slice(&krow);
            self.values[stream][layer][slot * vw..slot * vw + vw].copy_from_slice(&vrow);
        }
        Ok(())
    }

    fn add(&mut self, _frame: u64, _x: View, _y: View) -> Option<operators::Result<View>> {
        None
    }
}

struct Input {
    rows: &'static [u32],
    starts: &'static [u64],
}

/// A tap value for a stream's row and column, with NaN, +Inf and -Inf
/// planted in every stream.
fn tap(stream: usize, row: usize, col: usize) -> u16 {
    if col == stream && row == 0 {
        return 0x7fc0;
    }
    if col == stream + 1 && row == 0 {
        return 0x7f80;
    }
    if col == stream + 2 && row == 0 {
        return 0xff80;
    }
    ((stream
        .wrapping_mul(257)
        .wrapping_add(row.wrapping_mul(31))
        .wrapping_add(col.wrapping_mul(7))
        .wrapping_add(0x3f00))
        & 0x3fff) as u16
}

fn run(g: &Graph<'_>, input: &Input, stacked: bool, leak: bool) -> Cpu {
    let mut f = Cpu::init();
    f.leak = leak;
    let preparation = Preparation {
        mode: Mode::Bf16Reference,
        ..Preparation::default()
    };
    let width = C.tap_width();
    if stacked {
        let mut spans = [Span::default(); MAX_STREAMS];
        // production keeps a lone stream's own pass; the cell still stacks its
        // one span to compare the bytes
        let lone = [Span {
            stream: 0,
            first: 0,
            rows: input.rows[0],
        }];
        let plan: &[Span] = if input.rows.len() == 1 {
            &lone
        } else {
            absorb_batch::plan(input.rows, &mut spans).expect("NoPlan")
        };
        let last = plan[plan.len() - 1];
        let total = (last.first + last.rows) as usize;
        let taps = f.add(total as u32, width);
        let mut positions = vec![0u64; absorb_batch::MAX_ROWS as usize];
        for s in plan {
            for r in 0..s.rows as usize {
                positions[s.first as usize + r] = input.starts[s.stream as usize] + r as u64;
                let data = &mut f.views[taps.handle as usize - 1].data;
                for col in 0..width as usize {
                    data[(s.first as usize + r) * width as usize + col] =
                        tap(s.stream as usize, r, col);
                }
            }
        }
        execution::encode_stacked(
            &mut f,
            g,
            &preparation,
            1,
            &Stacked {
                taps,
                positions: &positions[..total],
                spans: plan,
            },
        )
        .unwrap();
        return f;
    }
    let mut absorbs: Vec<Option<Absorb<'_>>> = Vec::new();
    let mut positions = vec![vec![0u64; absorb_batch::MAX_ROWS as usize]; input.rows.len()];
    for (k, &rows) in input.rows.iter().enumerate() {
        for (r, slot) in positions[k].iter_mut().enumerate().take(rows as usize) {
            *slot = input.starts[k] + r as u64;
        }
    }
    for (k, &rows) in input.rows.iter().enumerate() {
        if rows == 0 {
            absorbs.push(None);
            continue;
        }
        let taps = f.add(rows, width);
        {
            let data = &mut f.views[taps.handle as usize - 1].data;
            for r in 0..rows as usize {
                for col in 0..width as usize {
                    data[r * width as usize + col] = tap(k, r, col);
                }
            }
        }
        absorbs.push(Some(Absorb {
            taps,
            positions: &positions[k][..rows as usize],
        }));
    }
    execution::encode_absorbs(&mut f, g, &preparation, 1, &absorbs[..input.rows.len()]).unwrap();
    f
}

fn same(x: &Cpu, y: &Cpu) -> bool {
    x.keys == y.keys && x.values == y.values
}

fn holds(x: &Cpu, value: u16) -> bool {
    x.keys
        .iter()
        .any(|stream| stream.iter().any(|layer| layer.contains(&value)))
}

const CELLS: [Input; 5] = [
    Input {
        rows: &[6],
        starts: &[13],
    },
    Input {
        rows: &[3, 1],
        starts: &[5, 14],
    },
    Input {
        rows: &[1, 7],
        starts: &[0, 9],
    },
    Input {
        rows: &[2, 5, 1, 4],
        starts: &[3, 12, 0, 7],
    },
    Input {
        rows: &[6, 0, 3, 1],
        starts: &[10, 0, 15, 2],
    },
];

/// Mirrors `absorb_batch_test.zig:202  test "qwen27 window: stacked absorb leaves each stream's caches byte-equal at 1, 2 and 4 streams with NaN and Inf planted"`.
#[test]
fn stacked_absorb_leaves_each_streams_caches_byte_equal_at_1_2_and_4_streams_with_nan_and_inf_planted()
 {
    let store = Store::init();
    let g = store.graph().unwrap();
    for cell in &CELLS {
        let apart = run(&g, cell, false, false);
        let together = run(&g, cell, true, false);
        assert!(same(&apart, &together));
        assert!(holds(&together, 0x7fc0));
        assert!(holds(&together, 0x7f80));
        assert!(holds(&together, 0xff80));
        assert_eq!(1, together.fusion_reads);
        let absorbing: u32 = cell.rows.iter().filter(|&&r| r > 0).count() as u32;
        assert_eq!(absorbing, apart.fusion_reads);
    }
}

/// Mirrors `absorb_batch_test.zig:229  test "qwen27 window: one absorbing stream keeps its own pass"`.
#[test]
fn one_absorbing_stream_keeps_its_own_pass() {
    let mut spans = [Span::default(); MAX_STREAMS];
    assert_eq!(None, absorb_batch::plan(&[0, 4, 0, 0], &mut spans));
    assert_eq!(None, absorb_batch::plan(&[4], &mut spans));
}

/// Mirrors `absorb_batch_test.zig:234  test "qwen27 window: the planted control, a row that depends on its pass, fails the byte comparison"`.
#[test]
fn the_planted_control_a_row_that_depends_on_its_pass_fails_the_byte_comparison() {
    let store = Store::init();
    let g = store.graph().unwrap();
    let apart = run(&g, &CELLS[3], false, true);
    let together = run(&g, &CELLS[3], true, true);
    assert!(!same(&apart, &together));
}

/// Port-added sanity: the `Attention` record keeps the all-slots mask default.
#[test]
fn port_added_attention_mask_default_is_all_slots() {
    assert_eq!(BlockMask::default(), BlockMask::AllSlots);
}
