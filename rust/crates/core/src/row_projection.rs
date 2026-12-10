//! The lane projection's path for chips without tensor units: row-layout
//! 2-, 4-, 6- and 8-bit weights, one read a window, each row its own fp32
//! sums.
//!
//! Port of `zig/src/core/row_projection.zig` (131 lines) — the weights'
//! validation, the pipeline set over the byte-identical kernel, and the
//! dispatch calls. macOS-gated (the Metal host).

#![cfg(target_os = "macos")]

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Device, Pipeline};

/// Why a row projection refused (upstream row_projection.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    UnsupportedRowShape,
    UnsupportedRowBits,
    UnsupportedExpertShape,
    NoRows,
    Compile(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedRowShape => write!(f, "the row projection's shape is unsupported"),
            Error::UnsupportedRowBits => write!(f, "the row projection's code width is unsupported"),
            Error::UnsupportedExpertShape => write!(f, "the expert stack's shape is unsupported"),
            Error::NoRows => write!(f, "the dispatch has no rows"),
            Error::Compile(m) => write!(f, "compile: {m}"),
        }
    }
}

impl std::error::Error for Error {}

/// Rows a weight read (the kernel's MB); a window takes batches of this,
/// then one row at a time.
pub const BATCH: usize = 2;

/// Output columns a simdgroup and simdgroups a threadgroup (the kernel's
/// RPS and SG).
pub const COLUMNS: usize = 4;
pub const GROUPS: usize = 2;

/// The code widths the kernels unpack.
pub const BIT_WIDTHS: [u8; 4] = [2, 4, 6, 8];

/// A group's sum of inputs for the bias term: fp32 in order (the tensor
/// path's xsum), or rounded to bf16 at each add (Nemotron's expert
/// kernels).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sum {
    F32,
    Bf16,
}

/// A matrix [n, k] as the checkpoint stores it: words \[n\]\[k·bits/32\],
/// scales and biases \[n\]\[k/group\] bf16, at byte offsets (upstream
/// row_projection.zig:21  Weights).
#[derive(Clone)]
pub struct Weights {
    pub w: tensorfold_metal::Buffer,
    pub w_off: usize,
    pub scales: tensorfold_metal::Buffer,
    pub s_off: usize,
    pub biases: tensorfold_metal::Buffer,
    pub b_off: usize,
    pub n: usize,
    pub k: usize,
    pub group: usize,
    pub bits: u8,
    pub sum: Sum,
}

impl Weights {
    pub fn validate(&self) -> Result<(), Error> {
        if self.n == 0
            || self.n % (COLUMNS * GROUPS) != 0
            || self.k == 0
            || self.k % 16 != 0
            || self.group < 16
            || self.group % 16 != 0
            || self.k % self.group != 0
            || 512 % self.group != 0
        {
            return Err(Error::UnsupportedRowShape);
        }
        if !BIT_WIDTHS.contains(&self.bits) {
            return Err(Error::UnsupportedRowBits);
        }
        Ok(())
    }

    /// The pipeline index: by code width, then the sum mode (upstream
    /// row_projection.zig:35  variant).
    pub fn variant(&self) -> usize {
        BIT_WIDTHS.iter().position(|&b| b == self.bits).unwrap() * 2
            + usize::from(self.sum == Sum::Bf16)
    }
}

/// `experts` matrices of one shape back to back in W, S and B; slot i reads
/// expert ids\[i\] on x row i / repeat (upstream row_projection.zig:45
/// Experts).
pub struct Experts {
    pub one: Weights, // the first matrix; the rest follow at its stride
    pub experts: usize,
    /// slots that share one x row (a token's top-k)
    pub repeat: usize,
}

impl Experts {
    pub fn validate(&self) -> Result<(), Error> {
        self.one.validate()?;
        if self.experts == 0 || self.experts > u32::MAX as usize || self.repeat == 0 || self.repeat > 16
        {
            return Err(Error::UnsupportedExpertShape);
        }
        Ok(())
    }
}

/// The pipeline set (upstream row_projection.zig:57  Pipelines; the
/// plain/relu2/indexed/indexed_relu2 variants by code width and sum mode).
pub struct Pipelines {
    pub plain: Vec<Pipeline>,
    pub relu2: Vec<Pipeline>,
    pub indexed: Vec<Pipeline>,
    pub indexed_relu2: Vec<Pipeline>,
}

const SOURCE: &str = include_str!("../../../kernels/metal/core/row_projection.metal");

impl Pipelines {
    pub fn load(device: &Device) -> Result<Pipelines, Error> {
        let lib =
            Library::from_source(device, SOURCE, CompileOptions::mlx()).map_err(Error::Compile)?;
        let mut p = Pipelines {
            plain: Vec::with_capacity(BIT_WIDTHS.len() * 2),
            relu2: Vec::with_capacity(BIT_WIDTHS.len() * 2),
            indexed: Vec::with_capacity(BIT_WIDTHS.len() * 2),
            indexed_relu2: Vec::with_capacity(BIT_WIDTHS.len() * 2),
        };
        for bits in BIT_WIDTHS {
            for sum in ["f32", "bf16"] {
                let i = bits as usize * 2 + usize::from(sum == "bf16");
                let _ = i;
                let mk = |name: String| -> Result<Pipeline, Error> {
                    lib.pipeline(device, &name, false).map_err(Error::Compile)
                };
                p.plain.push(mk(format!("tf_row_projection_q{bits}_{sum}"))?);
                p.relu2.push(mk(format!("tf_row_projection_relu2_q{bits}_{sum}"))?);
                p.indexed.push(mk(format!("tf_row_projection_indexed_q{bits}_{sum}"))?);
                p.indexed_relu2
                    .push(mk(format!("tf_row_projection_indexed_relu2_q{bits}_{sum}"))?);
            }
        }
        Ok(p)
    }
}

/// One dispatch: its pipeline, dims (K, N, group, rows or slots, experts,
/// repeat) and the grid; buffers x, W, S, B, dims, out at 0-5, ids at 6
/// (upstream row_projection.zig:76  Call).
pub struct Call {
    pub pipeline: Pipeline,
    pub dims: [i32; 6],
    pub groups: usize,
    pub slots: usize,
    pub threads: usize,
}

/// y[rows, n] = x[rows, k] W^T (relu squared with `relu2`), x and y bf16
/// rows (upstream row_projection.zig:84  call).
pub fn call(p: &Pipelines, w: &Weights, rows: usize, relu2: bool) -> Result<Call, Error> {
    w.validate()?;
    if rows == 0 {
        return Err(Error::NoRows);
    }
    let i = w.variant();
    Ok(Call {
        pipeline: if relu2 { p.relu2[i].clone() } else { p.plain[i].clone() },
        dims: [w.k as i32, w.n as i32, w.group as i32, rows as i32, 1, 1],
        groups: w.n / (COLUMNS * GROUPS),
        slots: 1,
        threads: 32 * GROUPS,
    })
}

/// y[slots, n] = x[slot / repeat] W[ids\[slot\]]^T; the grid's y is the slot
/// (upstream row_projection.zig:94  callIndexed).
pub fn call_indexed(p: &Pipelines, x: &Experts, slots: usize, relu2: bool) -> Result<Call, Error> {
    x.validate()?;
    if slots == 0 || slots % x.repeat != 0 || slots > u16::MAX as usize {
        return Err(Error::NoRows);
    }
    let i = x.one.variant();
    Ok(Call {
        pipeline: if relu2 { p.indexed_relu2[i].clone() } else { p.indexed[i].clone() },
        dims: [
            x.one.k as i32,
            x.one.n as i32,
            x.one.group as i32,
            slots as i32,
            x.experts as i32,
            x.repeat as i32,
        ],
        groups: x.one.n / (COLUMNS * GROUPS),
        slots,
        threads: 32 * GROUPS,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weights(n: usize, k: usize) -> Weights {
        Weights {
            w: uninit_buffer(),
            w_off: 0,
            scales: uninit_buffer(),
            s_off: 0,
            biases: uninit_buffer(),
            b_off: 0,
            n,
            k,
            group: 64,
            bits: 4,
            sum: Sum::F32,
        }
    }

    fn uninit_buffer() -> tensorfold_metal::Buffer {
        tensorfold_metal::Gpu::open()
            .expect("no gpu")
            .buffer_with_len(64)
    }

    /// An indexed call takes whole top-k groups of slots (upstream's
    /// test).
    #[test]
    fn the_indexed_call_pins() {
        let one = weights(64, 128);
        let x = Experts { one, experts: 4, repeat: 2 };
        x.validate().unwrap();
        assert!(matches!(
            Experts { one: weights(64, 128), experts: 0, repeat: 2 }.validate(),
            Err(Error::UnsupportedExpertShape)
        ));
        assert!(matches!(
            Experts { one: weights(64, 128), experts: 2, repeat: 17 }.validate(),
            Err(Error::UnsupportedExpertShape)
        ));
    }

    /// Shapes the row kernels serve (upstream's test).
    #[test]
    fn the_served_shapes_pin() {
        weights(10304, 2688).validate().unwrap();
        weights(2688, 3712).validate().unwrap();
        assert!(matches!(weights(2690, 2688).validate(), Err(Error::UnsupportedRowShape)));
        let mut g48 = weights(2688, 2688);
        g48.group = 48;
        assert!(matches!(g48.validate(), Err(Error::UnsupportedRowShape)));
        for bits in [8u8, 2, 6] {
            let mut w = weights(256, 2688);
            w.bits = bits;
            w.validate().unwrap();
        }
        let mut w = weights(256, 2688);
        w.bits = 3;
        assert!(matches!(w.validate(), Err(Error::UnsupportedRowBits)));
    }

    /// The pipelines compile over the byte-identical kernel (live).
    #[test]
    fn the_pipelines_compile() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the pipelines test skips");
            return;
        };
        let p = Pipelines::load(gpu.device()).unwrap();
        assert_eq!(8, p.plain.len());
        assert_eq!(8, p.indexed_relu2.len());
        // the dispatch calls pin their dims and grids
        let w = weights(64, 128);
        let c = call(&p, &w, 4, false).unwrap();
        assert_eq!([128i32, 64, 64, 4, 1, 1], c.dims);
        assert_eq!(64 / (COLUMNS * GROUPS), c.groups);
    }
}
