//! Mirrored walks for `absorb_batch_test.zig` (3 tests): host arithmetic
//! over real bytes — a stacked absorb leaves every stream's caches
//! byte-equal to its own absorb.
//!
//! Upstream: `zig/src/families/dflash/absorb_batch_test.zig:204`, `:224`
//! and `:230`. Labelled adaptations: Zig's zone arena becomes owned `Vec`
//! rows; the `Cpu` error set maps the unused operator slots to
//! [`operators::Error::DraftOperatorShape`]; `wyhash` is the port's
//! `tensorfold_core::wyhash`; the hash seeds use stable tensor identities
//! (shape and payload length) instead of upstream's pointer addresses so
//! separate store instances stay comparable while the same graph is reused
//! for the apart/together pair.

use tensorfold_core::dflash_checkpoint::{DType, Linear, Tensor};
use tensorfold_core::wyhash::Wyhash;

use crate::absorb_batch::{self, MAX_ROWS, Span};
use crate::config::Config;
use crate::execution::{self, Absorb, Stacked};
use crate::fixtures::{self, Store};
use crate::operators::{
    self, Attention, Context, Conv, Head, Lattice, Mode, Norm, Ops, Preparation, Rotary, View,
};

const MAX_STREAMS: usize = 4;
const LAYERS: usize = 5;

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
    fn new() -> Cpu {
        let c = fixtures::TOY;
        let window = c.window as usize;
        let kv_width = c.kv_width() as usize;
        Cpu {
            views: Vec::new(),
            keys: vec![vec![vec![0u16; window * kv_width]; LAYERS]; MAX_STREAMS],
            values: vec![vec![vec![0u16; window * kv_width]; LAYERS]; MAX_STREAMS],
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

    fn bytes_mut(&mut self, v: View) -> &mut [u16] {
        &mut self.views[v.handle as usize - 1].data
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
        let from = self.bytes(x).to_vec();
        let salt = if self.leak {
            seed.wrapping_add(x.rows as u64)
        } else {
            seed
        };
        let y = self.add(x.rows, width);
        let x_width = x.width as usize;
        let width_usize = width as usize;
        let to = self.bytes_mut(y);
        for r in 0..x.rows as usize {
            for col in 0..width_usize {
                let src = from[r * x_width + col % x_width];
                to[r * width_usize + col] = Self::mix(salt, src, col);
            }
        }
        y
    }
}

fn tensor_seed(t: &Tensor<'_>) -> u64 {
    let mut seed = (t.shape.len() as u64) << 48;
    for (i, dim) in t.shape.iter().enumerate() {
        seed = seed
            .wrapping_mul(131)
            .wrapping_add((i as u64) << 20)
            .wrapping_add(*dim as u64);
    }
    seed ^ (t.data.len() as u64)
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
        if weight.shape.get(1).copied() == Some(fixtures::TOY.tap_width() as usize) {
            self.fusion_reads += 1;
        }
        let width = weight.shape[0] as u32;
        Ok(self.map(x, width, tensor_seed(&weight)))
    }

    fn norm(&mut self, _frame: u64, x: View, p: Norm<'_>) -> operators::Result<View> {
        let seed = tensor_seed(&p.weight);
        Ok(self.map(x, x.width, seed))
    }

    fn embed(&mut self, _frame: u64, _weight: Linear<'_>, _ids: &[u32]) -> operators::Result<View> {
        not_in_absorb()
    }

    fn conv(&mut self, _frame: u64, _x: View, _p: Conv<'_>) -> operators::Result<View> {
        not_in_absorb()
    }

    fn rope(&mut self, _frame: u64, x: View, a: Rotary<'_>) -> operators::Result<View> {
        let from = self.bytes(x).to_vec();
        let positions = a.positions.to_vec();
        let y = self.add(x.rows, x.width);
        let width = x.width as usize;
        let to = self.bytes_mut(y);
        for r in 0..x.rows as usize {
            for col in 0..width {
                to[r * width + col] = Self::mix(positions[r], from[r * width + col], col);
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
        count: u32,
    ) -> operators::Result<View> {
        let width = x.width as usize;
        let start = first as usize * width;
        let len = count as usize * width;
        let src = self.bytes(x)[start..][..len].to_vec();
        let y = self.add(count, x.width);
        self.bytes_mut(y).copy_from_slice(&src);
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
        let k_width = keys.width as usize;
        let v_width = values.width as usize;
        let k_data = self.bytes(keys).to_vec();
        let v_data = self.bytes(values).to_vec();
        let c = fixtures::TOY;
        for (r, &p) in positions.iter().enumerate() {
            let slot = (p % c.window as u64) as usize;
            let k_start = slot * k_width;
            self.keys[stream as usize][layer as usize][k_start..][..k_width]
                .copy_from_slice(&k_data[r * k_width..][..k_width]);
            let v_start = slot * v_width;
            self.values[stream as usize][layer as usize][v_start..][..v_width]
                .copy_from_slice(&v_data[r * v_width..][..v_width]);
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

/// A tap value for a stream's row and column, with NaN, +Inf and -Inf planted
/// in every stream (absorb_batch_test.zig:157).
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
    (stream
        .wrapping_mul(257)
        .wrapping_add(row.wrapping_mul(31))
        .wrapping_add(col.wrapping_mul(7))
        .wrapping_add(0x3f00)
        & 0x3fff) as u16
}

fn run(
    g: &crate::weights::Graph<'_>,
    input: &Input,
    stacked: bool,
    leak: bool,
) -> Result<Cpu, Box<dyn std::error::Error>> {
    let mut f = Cpu::new();
    f.leak = leak;
    let preparation = Preparation {
        mode: Mode::Bf16Reference,
        ..Preparation::default()
    };
    let c = &g.config;
    let width = c.tap_width();
    let width_usize = width as usize;
    if stacked {
        let mut spans = [Span::default(); MAX_STREAMS];
        let lone = [Span {
            stream: 0,
            first: 0,
            rows: input.rows[0],
        }];
        let plan: &[Span] = if input.rows.len() == 1 {
            &lone
        } else {
            absorb_batch::plan(input.rows, &mut spans).ok_or("NoPlan")?
        };
        let last = plan[plan.len() - 1];
        let total = (last.first + last.rows) as usize;
        let taps = f.add(total as u32, width);
        let mut positions = [0u64; MAX_ROWS as usize];
        for s in plan {
            for r in 0..s.rows as usize {
                positions[s.first as usize + r] = input.starts[s.stream as usize] + r as u64;
                for col in 0..width_usize {
                    let value = tap(s.stream as usize, r, col);
                    f.bytes_mut(taps)[(s.first as usize + r) * width_usize + col] = value;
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
        )?;
        return Ok(f);
    }
    let mut taps_views: Vec<Option<View>> = vec![None; input.rows.len()];
    let mut positions = [[0u64; MAX_ROWS as usize]; MAX_STREAMS];
    for (k, &rows) in input.rows.iter().enumerate() {
        if rows == 0 {
            continue;
        }
        let taps = f.add(rows, width);
        let positions_k = &mut positions[k][..rows as usize];
        for (r, pos) in positions_k.iter_mut().enumerate() {
            *pos = input.starts[k] + r as u64;
            for col in 0..width_usize {
                let value = tap(k, r, col);
                f.bytes_mut(taps)[r * width_usize + col] = value;
            }
        }
        taps_views[k] = Some(taps);
    }
    let mut absorbs: Vec<Option<Absorb<'_>>> = Vec::with_capacity(input.rows.len());
    for (k, &rows) in input.rows.iter().enumerate() {
        absorbs.push(taps_views[k].map(|taps| Absorb {
            taps,
            positions: &positions[k][..rows as usize],
        }));
    }
    execution::encode_absorbs(&mut f, g, &preparation, 1, &absorbs)?;
    Ok(f)
}

fn same(x: &Cpu, y: &Cpu) -> bool {
    for ((xk, yk), (xv, yv)) in x
        .keys
        .iter()
        .zip(&y.keys)
        .zip(x.values.iter().zip(&y.values))
    {
        for ((a, b), (d, e)) in xk.iter().zip(yk).zip(xv.iter().zip(yv)) {
            if a != b || d != e {
                return false;
            }
        }
    }
    true
}

fn holds(x: &Cpu, value: u16) -> bool {
    x.keys.iter().flatten().any(|layer| layer.contains(&value))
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

/// Mirrors `absorb_batch_test.zig:204` "qwen27 window: stacked absorb leaves
/// each stream's caches byte-equal at 1, 2 and 4 streams with NaN and Inf
/// planted".
#[test]
fn qwen27_window_stacked_absorb_leaves_caches_byte_equal() {
    let store = Store::init();
    let g = store.graph().unwrap();
    for cell in &CELLS {
        let apart = run(&g, cell, false, false).unwrap();
        let together = run(&g, cell, true, false).unwrap();
        assert!(same(&apart, &together));
        assert!(holds(&together, 0x7fc0));
        assert!(holds(&together, 0x7f80));
        assert!(holds(&together, 0xff80));
        assert_eq!(1, together.fusion_reads);
        let absorbing: u32 = cell.rows.iter().map(|&r| u32::from(r > 0)).sum();
        assert_eq!(absorbing, apart.fusion_reads);
    }
}

/// Mirrors `absorb_batch_test.zig:224` "qwen27 window: one absorbing stream
/// keeps its own pass".
#[test]
fn qwen27_window_one_absorbing_stream_keeps_its_own_pass() {
    let mut spans = [Span::default(); MAX_STREAMS];
    assert_eq!(None, absorb_batch::plan(&[0, 4, 0, 0], &mut spans));
    assert_eq!(None, absorb_batch::plan(&[4], &mut spans));
}

/// Mirrors `absorb_batch_test.zig:230` "qwen27 window: the planted control,
/// a row that depends on its pass, fails the byte comparison".
#[test]
fn qwen27_window_planted_control_fails_the_byte_comparison() {
    let store = Store::init();
    let g = store.graph().unwrap();
    let apart = run(&g, &CELLS[3], false, true).unwrap();
    let together = run(&g, &CELLS[3], true, true).unwrap();
    assert!(!same(&apart, &together));
}
