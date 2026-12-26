//! A safe host launch recorder for the GLM CUDA host tests: every kernel call
//! records its function id, grid, block, dynamic shared bytes and argument
//! values (each zero-extended to `u64`, as the Zig test's `Seen` reads them).
//!
//! Port of the `Launch` fake in `zig/src/families/glm/cuda_latent_test.zig`
//! (lines 10-65) and `cuda_glue.zig`'s launch-argument order. Device launches
//! themselves are replaced by the recorder; no FFI or pointers are used.

use std::cell::RefCell;
use std::rc::Rc;

/// The most argument values a `Seen` row carries (`cuda_latent_test.zig:11`).
pub const MAX_SEEN_ARGS: usize = 16;

/// One launch as the driver saw it: function id, grid, block, dynamic shared
/// bytes and the argument values.
///
/// Upstream: `cuda_latent_test.zig:11  const Seen`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seen {
    pub id: usize,
    pub grid: [u32; 3],
    pub block: u32,
    pub shared: u32,
    pub args: [u64; MAX_SEEN_ARGS],
}

/// One handle to a recorded kernel function (`cuda.Function`'s host handle).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Function {
    pub id: usize,
}

impl Function {
    #[must_use]
    pub fn new(id: usize) -> Function {
        Function { id }
    }
}

/// The argument builder: values keep the low bits of the C parameter they
/// stand for (8-byte pointers/counts, or 4-byte ints/floats).
#[derive(Clone, Debug, Default)]
pub struct Args {
    vals: Vec<u64>,
}

impl Args {
    #[must_use]
    pub fn new() -> Args {
        Args { vals: Vec::new() }
    }

    /// An 8-byte pointer or count.
    pub fn add64(&mut self, v: u64) -> &mut Args {
        self.vals.push(v);
        self
    }

    /// An 8-byte signed count (`i64`, non-negative here).
    pub fn add_i64(&mut self, v: i64) -> &mut Args {
        self.vals.push(v as u64);
        self
    }

    /// An 8-byte `usize`.
    pub fn add_usize(&mut self, v: usize) -> &mut Args {
        self.vals.push(v as u64);
        self
    }

    /// A 4-byte `c_int`, zero-extended as the fake's `*const u32` read is.
    pub fn add_i32(&mut self, v: i32) -> &mut Args {
        self.vals.push(u64::from(v as u32));
        self
    }

    /// A 4-byte `c_uint`.
    pub fn add_u32(&mut self, v: u32) -> &mut Args {
        self.vals.push(u64::from(v));
        self
    }

    /// A 4-byte `f32`, zero-extended as its bit pattern.
    pub fn add_f32(&mut self, v: f32) -> &mut Args {
        self.vals.push(u64::from(v.to_bits()));
        self
    }

    #[must_use]
    pub fn values(&self) -> &[u64] {
        &self.vals
    }
}

/// The test harness's simulated merge output: a host byte buffer at a virtual
/// address plus the optional row counts array at another virtual address.
#[derive(Clone, Debug)]
pub struct MergeSim {
    pub out: u64,
    pub bytes: Vec<u8>,
    pub counts: Option<(u64, Vec<u32>)>,
}

/// The recorder behind one `Set`: the launches in order, and the merge-write
/// simulation switch.
#[derive(Clone, Debug, Default)]
pub struct Recorder {
    pub seen: Vec<Seen>,
    pub simulate_merges: bool,
    pub merge: Option<MergeSim>,
}

impl Recorder {
    #[must_use]
    pub fn new() -> Recorder {
        Recorder::default()
    }

    /// Clears the recorded launches and simulation switch (the fake driver's
    /// `Launch.n = 0`).
    pub fn reset(&mut self) {
        self.seen.clear();
        self.simulate_merges = false;
        self.merge = None;
    }

    /// Records one launch, truncating to the fake's 16-word `args`.
    pub fn record(
        &mut self,
        id: usize,
        grid: [u32; 3],
        block: u32,
        shared: u32,
        args: &[u64],
    ) -> Seen {
        let mut vals = [0u64; MAX_SEEN_ARGS];
        for (slot, v) in vals.iter_mut().zip(args.iter()) {
            *slot = *v;
        }
        let seen = Seen {
            id,
            grid,
            block,
            shared,
            args: vals,
        };
        self.seen.push(seen);
        seen
    }

    /// The launches of function `id`, in order.
    #[must_use]
    pub fn of(&self, id: usize) -> Vec<Seen> {
        self.seen.iter().copied().filter(|s| s.id == id).collect()
    }

    /// Port of `Launch.mergeWrites`: the merge launch writes bf16 rows of
    /// `latent_width` (512) columns to `args[3]`; sparse merges skip count-zero
    /// rows, reading `u32` counts at `args[4]`.
    pub fn merge_writes(&mut self, s: &Seen) {
        let Some(sim) = self.merge.as_mut() else {
            return;
        };
        let rows = s.args[5] as usize;
        let heads = s.args[6] as usize;
        let stride = heads * crate::cuda_latent::LATENT_WIDTH * 2;
        let sparse = s.args[8] != 0;
        let counts = if sparse {
            sim.counts.as_ref().and_then(|(addr, counts)| {
                (*addr == s.args[4]).then_some(counts.as_slice())
            })
        } else {
            None
        };
        for r in 0..rows {
            if sparse && counts.is_some_and(|c| c[r] == 0) {
                continue;
            }
            let start = r * stride;
            if start + stride <= sim.bytes.len() && sim.out == s.args[3] {
                sim.bytes[start..start + stride].fill(if sparse { 0x5a } else { 0xd3 });
            }
        }
    }
}

/// A shared recorder handle, cloned into each `Set`.
pub type SharedRecorder = Rc<RefCell<Recorder>>;

#[must_use]
pub fn shared_recorder() -> SharedRecorder {
    Rc::new(RefCell::new(Recorder::new()))
}

/// The `ops` module's fake handles: `tf_glm_dsa_tokens` (301) and
/// `tf_glm_add_i32` (302).
///
/// Upstream: `cuda_latent_test.zig:100  const Ops` / `ops_ids`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ops {
    pub dsa_tokens: Function,
    pub add_i32: Function,
}

impl Default for Ops {
    fn default() -> Ops {
        Ops {
            dsa_tokens: Function::new(301),
            add_i32: Function::new(302),
        }
    }
}

impl Ops {
    /// Resolves a named `ops` function: `tf_glm_dsa_tokens` is 301, any
    /// other name is 302 (the fake module's rule).
    #[must_use]
    pub fn function(&self, name: &str) -> Function {
        if name == "tf_glm_dsa_tokens" {
            self.dsa_tokens
        } else {
            Function::new(302)
        }
    }
}
