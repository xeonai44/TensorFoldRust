//! Prompt products at any MLX width: which weights take which width.
//!
//! Port of `zig/src/families/flashnext/prompt_w.zig:14-119` (the width
//! records, the weight/pipeline registry, its queries, the qmmw compile and
//! the registry fill). `attach` waits on a whole-prompt fixture.
//!
//! The qmmw kernel text is upstream's `kernels/metal/prefill/qmmw_nax.metal`,
//! copied byte-identically.

use crate::prompt_index_source;
use crate::replay::{Buf, Hc, Run};
use tensorfold_metal::{Device, Library, Pipeline};

/// One width's kernels: dense, split-K, sorted-expert gathers (32, 64, 128
/// rows) and fused gate/up (32, 64 rows) (prompt_w.zig:15 Pipes).
#[derive(Clone)]
pub struct Pipes {
    pub qmm: Pipeline,
    pub splitk: Pipeline,
    pub gather: [Pipeline; 3],
    pub gu: [Pipeline; 2],
    /// The gathers that read scales and biases through the index
    /// (prompt_w.zig:16 Gathers).
    pub ix: Option<Gathers>,
}

/// One library's gathers by tile size (prompt_w.zig:17 Gathers).
#[derive(Clone)]
pub struct Gathers {
    pub gather: [Pipeline; 3],
    pub gu: [Pipeline; 2],
}

/// A fused member: its rows and width, in member order
/// (prompt_w.zig:20 Part).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    pub rows: usize,
    pub bits: u8,
    pub group: u16,
}

/// A weight at a width other than 6/32: one width, or members of their own
/// widths (prompt_w.zig:23 Weight).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Weight {
    pub bits: u8,
    pub group: u16,
    pub parts: Vec<Part>,
}

/// A weight's device buffer and offset (prompt_w.zig:26 Key).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub id: usize,
    pub off: usize,
}

/// Every prompt weight by buffer and offset (6/32 too: a missing one is
/// refused, never read at 6 bits) and its kernels
/// (prompt_w.zig:29 Wide).
#[derive(Default)]
pub struct Wide {
    pub weights: std::collections::HashMap<Key, Weight>,
    pub pipes: std::collections::HashMap<u32, Pipes>,
    /// A launch met a weight or width the load did not register: the prompt
    /// pass fails (prompt_w.zig:32 missed).
    pub missed: bool,
}

/// The registry's refusals (prompt_w.zig:54 check).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptError {
    PromptWeightWidthUnknown,
}

impl std::fmt::Display for PromptError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PromptError::PromptWeightWidthUnknown => "PromptWeightWidthUnknown",
        })
    }
}

impl std::error::Error for PromptError {}

/// The key of a weight buffer (prompt_w.zig:58 key).
pub fn key(b: &Buf) -> Key {
    Key {
        id: b.b.id() as usize,
        off: b.off,
    }
}

/// A width pair as a weight (prompt_w.zig:99 width).
pub fn width(v: [usize; 2]) -> Weight {
    Weight {
        bits: v[0] as u8,
        group: v[1] as u16,
        parts: Vec::new(),
    }
}

/// The recorded 6/32 width (prompt_w.zig:114 six).
pub const SIX: Weight = Weight {
    bits: 6,
    group: 32,
    parts: Vec::new(),
};

impl Wide {
    /// The weight's width when not 6/32 (none: the recorded 6/32 launch); an
    /// unregistered weight marks `missed` (prompt_w.zig:35 wide).
    pub fn wide(&mut self, b: &Buf) -> Option<Weight> {
        let Some(got) = self.weights.get(&key(b)) else {
            self.missed = true;
            return None;
        };
        if got.parts.is_empty() && got.bits == 6 && got.group == 32 {
            None
        } else {
            Some(got.clone())
        }
    }

    /// The kernels at a width compiled at load; one never compiled marks
    /// `missed` and any width's kernels answer meanwhile
    /// (prompt_w.zig:44 of).
    pub fn of(&mut self, bits: u8, group: u16) -> Option<&Pipes> {
        let k = u32::from(bits) << 16 | u32::from(group);
        if !self.pipes.contains_key(&k) {
            self.missed = true;
            return self.pipes.values().next();
        }
        self.pipes.get(&k)
    }

    /// The pass's refusal when a launch met a weight or width the load did
    /// not register (prompt_w.zig:53 check).
    ///
    /// # Errors
    /// [`PromptError::PromptWeightWidthUnknown`] when anything was missed.
    pub fn check(&self) -> Result<(), PromptError> {
        if self.missed {
            return Err(PromptError::PromptWeightWidthUnknown);
        }
        Ok(())
    }
}

/// Why a prompt width refused: the source patch or the Metal compile.
#[derive(Debug)]
pub enum CompileError {
    Patch(crate::fsr_source::FsrError),
    Compile(String),
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CompileError::Patch(e) => e.fmt(f),
            CompileError::Compile(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for CompileError {}

impl From<crate::fsr_source::FsrError> for CompileError {
    fn from(e: crate::fsr_source::FsrError) -> Self {
        CompileError::Patch(e)
    }
}

fn pipeline(device: &Device, lib: &Library, name: &str) -> Result<Pipeline, CompileError> {
    lib.pipeline(device, name, false)
        .map_err(CompileError::Compile)
}

/// One library's gathers by tile size (prompt_w.zig:66 gathers).
fn gathers(device: &Device, lib: &Library) -> Result<Gathers, CompileError> {
    Ok(Gathers {
        gather: [
            pipeline(device, lib, "tf_gather_qmmw_nax_32")?,
            pipeline(device, lib, "tf_gather_qmmw_nax_64")?,
            pipeline(device, lib, "tf_gather_qmmw_nax_128")?,
        ],
        gu: [
            pipeline(device, lib, "tf_gather_guw_nax_32")?,
            pipeline(device, lib, "tf_gather_guw_nax_64")?,
        ],
    })
}

/// `body` at `bits`/`group` with nax.h inlined for this GPU
/// (prompt_w.zig:73 library).
fn library(device: &Device, body: &str, bits: u8, group: u16) -> Result<Library, CompileError> {
    let patched = tensorfold_core::qmmw_source::source(body.as_bytes(), bits, group);
    let text = String::from_utf8(patched).expect("the qmmw source is text");
    let text = tensorfold_core::frags::source(device, &text);
    Library::from_source(
        device,
        &text,
        tensorfold_metal::library::CompileOptions::mlx(),
    )
    .map_err(CompileError::Compile)
}

/// qmmw_nax at `bits`/`group` with nax.h inlined for this GPU; with the scale
/// index, 4/32 gathers read through it (prompt_w.zig:79 compile; upstream
/// reads `sb_index` and the FSR window from the run, the port takes the flag).
///
/// # Errors
/// The index patch's refusal or the Metal compile's.
pub fn compile(
    device: &Device,
    body: &str,
    bits: u8,
    group: u16,
    index: bool,
) -> Result<Pipes, CompileError> {
    let lib = library(device, body, bits, group)?;
    let g = gathers(device, &lib)?;
    let ix = if index && bits == 4 && group == 32 {
        let index_body = prompt_index_source::patch(body)?;
        Some(gathers(
            device,
            &library(device, &index_body, bits, group)?,
        )?)
    } else {
        None
    };
    Ok(Pipes {
        qmm: pipeline(device, &lib, "tf_qmmw_t_nax")?,
        splitk: pipeline(device, &lib, "tf_qmmw_splitk_nax")?,
        gather: g.gather,
        gu: g.gu,
        ix,
    })
}

/// Compile a width's kernels once into the registry (prompt_w.zig:87 need).
fn need(
    w: &mut Wide,
    device: &Device,
    body: &str,
    bits: u8,
    group: u16,
    index: bool,
) -> Result<(), CompileError> {
    let k = u32::from(bits) << 16 | u32::from(group);
    if let std::collections::hash_map::Entry::Vacant(slot) = w.pipes.entry(k) {
        slot.insert(compile(device, body, bits, group, index)?);
    }
    Ok(())
}

/// Register one weight and every kernel width it launches
/// (prompt_w.zig:92 put).
fn put(
    w: &mut Wide,
    device: &Device,
    body: &str,
    b: Buf,
    weight: Weight,
    index: bool,
) -> Result<(), CompileError> {
    w.weights.insert(key(&b), weight.clone());
    if weight.parts.is_empty() && weight.bits == 6 && weight.group == 32 {
        return Ok(());
    }
    if weight.parts.is_empty() {
        return need(w, device, body, weight.bits, weight.group, index);
    }
    for p in &weight.parts {
        need(w, device, body, p.bits, p.group, index)?;
    }
    Ok(())
}

/// A pack_mlx projection's `.parts` table, when it has one
/// (prompt_w.zig:104 parts).
///
/// # Errors
/// The runner's: a missing tensor or a byte count not in words.
pub fn parts(r: &Run, stem: &str) -> Result<Option<Vec<Part>>, crate::replay::Error> {
    let name = format!("{stem}.parts");
    if !r.index.contains_key(&name) {
        return Ok(None);
    }
    let e = r.entry(&name)?;
    if e.len % 4 != 0 {
        return Err(crate::replay::Error::BadPackTable);
    }
    let mut bytes = vec![0u8; e.len];
    crate::replay::read_all(e.fd, &mut bytes, e.at)?;
    let t: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes(c.try_into().expect("4 bytes")))
        .collect();
    Ok(Some(
        t.chunks_exact(3)
            .map(|c| Part {
                rows: c[0] as usize,
                bits: c[1] as u8,
                group: c[2] as u16,
            })
            .collect(),
    ))
}

/// A hyper-connection's up weight and its down projection's split-K width
/// (prompt_w.zig:116 hc; upstream keeps it private to the prompt pass, the
/// port surfaces it while `attach` is deferred).
pub fn hc(
    w: &mut Wide,
    device: &Device,
    body: &str,
    h: &Hc,
    index: bool,
) -> Result<(), CompileError> {
    put(
        w,
        device,
        body,
        h.uw.clone(),
        match h.w {
            Some(hw) => width(hw[1]),
            None => SIX,
        },
        index,
    )?;
    if let Some(hw) = h.w {
        need(w, device, body, hw[0][0] as u8, hw[0][1] as u16, index)?;
    }
    Ok(())
}

// attach (:122) is deferred: it walks a whole `Prompt`, whose fixture the
// port does not have yet.

/// Members of one width are one product at that width; several widths stay
/// members (prompt_w.zig:149 uniformOr).
pub fn uniform_or(parts: &[Part]) -> Weight {
    for x in &parts[1..] {
        if x.bits != parts[0].bits || x.group != parts[0].group {
            return Weight {
                bits: 0,
                group: 0,
                parts: parts.to_vec(),
            };
        }
    }
    Weight {
        bits: parts[0].bits,
        group: parts[0].group,
        parts: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_metal::{Gpu, Library};

    fn one_pipe(r: &tensorfold_metal::Device) -> Pipeline {
        let lib = Library::from_source(
            r,
            "[[kernel]] void nothing() {}",
            tensorfold_metal::library::CompileOptions::mlx(),
        )
        .unwrap();
        lib.pipeline(r, "nothing", false).unwrap()
    }

    /// A wide weight is found under any spelling of its buffer, the 6/32
    /// recorded one is the plain launch, and a miss is refused
    /// (prompt_w.zig:35, 44, 53).
    #[test]
    fn the_registry_resolves_weights_and_widths_and_refuses_a_miss() {
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let pipe = one_pipe(gpu.device());
        let pipes = Pipes {
            qmm: pipe.clone(),
            splitk: pipe.clone(),
            gather: [pipe.clone(), pipe.clone(), pipe.clone()],
            gu: [pipe.clone(), pipe.clone()],
            ix: None,
        };
        let mut w = Wide::default();
        w.pipes.insert(4 << 16 | 32, pipes);
        assert!(w.of(4, 32).is_some());
        assert!(!w.missed);
        // an uncompiled width falls back to any compiled one and misses
        assert!(w.of(8, 64).is_some());
        assert!(w.missed);
        assert_eq!(w.check(), Err(PromptError::PromptWeightWidthUnknown));

        w.missed = false;
        let b = Buf {
            b: gpu.buffer_with_len(8),
            off: 0,
        };
        w.weights.insert(
            key(&b),
            Weight {
                bits: 6,
                group: 32,
                parts: Vec::new(),
            },
        );
        assert!(w.wide(&b).is_none());
        assert!(!w.missed);
        w.weights.insert(
            key(&b),
            Weight {
                bits: 4,
                group: 32,
                parts: Vec::new(),
            },
        );
        assert!(w.wide(&b).is_some());
        let other = Buf {
            b: gpu.buffer_with_len(8),
            off: 0,
        };
        assert!(w.wide(&other).is_none());
        assert!(w.missed);
    }

    /// Members of one width collapse; several widths stay members
    /// (prompt_w.zig:149).
    #[test]
    fn members_of_one_width_collapse_and_several_stay_members() {
        let one = [
            Part {
                rows: 4,
                bits: 4,
                group: 32,
            },
            Part {
                rows: 2,
                bits: 4,
                group: 32,
            },
        ];
        assert_eq!(
            uniform_or(&one),
            Weight {
                bits: 4,
                group: 32,
                parts: Vec::new()
            }
        );
        let mixed = [
            Part {
                rows: 4,
                bits: 4,
                group: 32,
            },
            Part {
                rows: 2,
                bits: 8,
                group: 64,
            },
        ];
        let w = uniform_or(&mixed);
        assert_eq!(w.parts, mixed);
    }

    /// The compile walk: the recorded qmmw kernel compiles at a width, and at
    /// 4/32 with the index its gathers read through the index too.
    #[test]
    fn the_qmmw_kernel_compiles_and_its_index_gathers_with_the_index() {
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let device = gpu.device();
        const BODY: &str = include_str!("../../../kernels/metal/prefill/qmmw_nax.metal");
        let plain = compile(device, BODY, 6, 32, false).unwrap();
        assert!(plain.ix.is_none());
        let indexed = compile(device, BODY, 4, 32, true).unwrap();
        assert!(indexed.ix.is_some());
    }

    /// The registry fill: a hyper-connection at 4/32 down and 8/64 up compiles
    /// both widths and records its up weight; a 6/32 one compiles nothing.
    #[test]
    fn a_hyper_connection_fills_the_registry_at_its_widths() {
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let device = gpu.device();
        const BODY: &str = include_str!("../../../kernels/metal/prefill/qmmw_nax.metal");
        let b = |len: usize| Buf {
            b: gpu.buffer_with_len(len),
            off: 0,
        };
        let mut wide = Wide::default();
        let connection = Hc {
            scale: b(8),
            dw: b(8),
            ds: b(8),
            db: b(8),
            uw: b(8),
            us: b(8),
            ub: b(8),
            w: Some([[4, 32], [8, 64]]),
        };
        hc(&mut wide, device, BODY, &connection, false).unwrap();
        assert_eq!(wide.pipes.len(), 2);
        assert!(wide.pipes.contains_key(&(4u32 << 16 | 32)));
        assert!(wide.pipes.contains_key(&(8u32 << 16 | 64)));
        assert_eq!(wide.weights.len(), 1);

        let recorded = Hc {
            w: None,
            ..connection
        };
        let mut plain = Wide::default();
        hc(&mut plain, device, BODY, &recorded, false).unwrap();
        assert!(plain.pipes.is_empty());
        assert_eq!(plain.weights.len(), 1);
    }

    /// A projection's `.parts` table read into members, none when absent.
    #[test]
    fn a_projections_parts_table_reads_into_members() {
        use crate::pack_io::Out;
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let mut out = Out::init();
        let table: Vec<u8> = [4u32, 8, 64, 2, 4, 32]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect();
        out.put("L0.att.proj.parts", "U32", &[2, 3], table);
        let path = std::env::temp_dir().join(format!(
            "fz-prompt-parts-{}.safetensors",
            std::process::id()
        ));
        out.write(path.to_str().unwrap(), "test").unwrap();
        let mut r = Run::init(gpu);
        r.index_file(path.to_str().unwrap()).unwrap();
        let found = parts(&r, "L0.att.proj").unwrap().unwrap();
        assert_eq!(
            found,
            [
                Part {
                    rows: 4,
                    bits: 8,
                    group: 64
                },
                Part {
                    rows: 2,
                    bits: 4,
                    group: 32
                }
            ]
        );
        assert_eq!(parts(&r, "L0.att.missing").unwrap(), None);
        std::fs::remove_file(&path).unwrap();
    }
}
