//! Keyed Metal draws and raw BF16 argmax reuse the maintained images;
//! readback contains token IDs only.
//!
//! Port of `zig/src/families/qwen4/metal_draw.zig` (122 lines): the host
//! arithmetic `draw_bytes`, the kernel sources, and the generic [`Drawer`]
//! over the [`DrawBackend`] seam. The real Metal backend rides the unported
//! Metal host/engine stack; the recording walk mirrors
//! `draw_recording_test.zig` over a host-owned backend.

use crate::arena::{ArenaError, Kind, Tensor};
use crate::draw_inputs::{self, DrawError as InputError};
use tensorfold_engine::Sampling;

/// The draw's refusal (upstream's `error.Qwen4DrawShape`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4DrawShape;

impl std::fmt::Display for Qwen4DrawShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Qwen4DrawShape")
    }
}

impl std::error::Error for Qwen4DrawShape {}

/// The source generator's refusal (upstream's `error.Qwen4DrawSource`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawSourceError {
    Qwen4DrawSource,
}

impl std::fmt::Display for DrawSourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Qwen4DrawSource")
    }
}

impl std::error::Error for DrawSourceError {}

/// The replay glue the argmax source is cut from
/// (upstream `core.replay_glue`).
pub const REPLAY_GLUE: &str = tensorfold_flashnext::replay_glue_source::TEXT;

/// The full-vocabulary keyed sampler image
/// (upstream `@embedFile("../../../kernels/metal/nemotron_sample.metal")`).
pub const SAMPLE_SOURCE: &str = include_str!("../../../kernels/metal/qwen4/draw_sample.metal");

/// The grammar-mask image
/// (upstream `@embedFile("../../../kernels/metal/core/grammar_mask.metal")`).
pub const GRAMMAR_MASK_SOURCE: &str =
    include_str!("../../../kernels/metal/core/grammar_mask.metal");

/// The three pipeline names in load order (upstream metal_draw.zig:31).
pub const PIPELINE_NAMES: [&str; 3] = ["tf_sample_full", "fz_argmax", "tf_grammar_mask"];

/// One draw image (upstream metal_draw.zig:4 source): index 0 is the keyed
/// sampler, 1 the replay glue's `fz_argmax`, 2 the grammar mask.
pub fn source(index: usize, replay: &str) -> Result<String, DrawSourceError> {
    match index {
        0 => Ok(SAMPLE_SOURCE.to_string()),
        1 => {
            let body =
                tensorfold_flashnext::geometry_source::function(replay, "kernel void fz_argmax(")
                    .map_err(|_| DrawSourceError::Qwen4DrawSource)?;
            Ok(format!(
                "#include <metal_stdlib>\nusing namespace metal;\n{body}"
            ))
        }
        2 => Ok(GRAMMAR_MASK_SOURCE.to_string()),
        _ => Err(DrawSourceError::Qwen4DrawSource),
    }
}

/// The draw buffers' bytes: the metadata words and one u32 a row plus the
/// streams (upstream metal_draw.zig:119 drawBytes).
pub fn draw_bytes(vocab: usize, rows: usize, streams: usize) -> Result<usize, Qwen4DrawShape> {
    if vocab == 0
        || rows == 0
        || rows > 128
        || streams == 0
        || streams > 128
        || rows > u32::MAX as usize / vocab
    {
        return Err(Qwen4DrawShape);
    }
    rows.checked_mul(1 + vocab.div_ceil(32))
        .and_then(|v| v.checked_add(rows.checked_add(streams)?))
        .and_then(|v| v.checked_mul(4))
        .ok_or(Qwen4DrawShape)
}

/// A dispatch extent (upstream `M.Size`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Size {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

impl Size {
    /// The extent of `x` by `y` by `z` (upstream `Size.of`).
    pub fn of(x: usize, y: usize, z: usize) -> Size {
        Size {
            width: x,
            height: y,
            depth: z,
        }
    }
}

/// The drawer's refusals (upstream's inferred error set plus the backend's).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawError<E> {
    Qwen4DrawShape,
    Qwen4DrawBuffer,
    Qwen4DrawMask,
    Qwen4DrawPosition,
    Qwen4DrawRule,
    Qwen4EmptyDrawMask,
    Qwen4DrawSource,
    Qwen4DrawThreads,
    Qwen4DrawToken,
    Qwen4CommandSessionMissing,
    Overflow,
    Backend(E),
}

impl<E: std::fmt::Display> std::fmt::Display for DrawError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DrawError::Qwen4DrawShape => f.write_str("Qwen4DrawShape"),
            DrawError::Qwen4DrawBuffer => f.write_str("Qwen4DrawBuffer"),
            DrawError::Qwen4DrawMask => f.write_str("Qwen4DrawMask"),
            DrawError::Qwen4DrawPosition => f.write_str("Qwen4DrawPosition"),
            DrawError::Qwen4DrawRule => f.write_str("Qwen4DrawRule"),
            DrawError::Qwen4EmptyDrawMask => f.write_str("Qwen4EmptyDrawMask"),
            DrawError::Qwen4DrawSource => f.write_str("Qwen4DrawSource"),
            DrawError::Qwen4DrawThreads => f.write_str("Qwen4DrawThreads"),
            DrawError::Qwen4DrawToken => f.write_str("Qwen4DrawToken"),
            DrawError::Qwen4CommandSessionMissing => f.write_str("Qwen4CommandSessionMissing"),
            DrawError::Overflow => f.write_str("Overflow"),
            DrawError::Backend(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for DrawError<E> {}

impl<E> From<Qwen4DrawShape> for DrawError<E> {
    fn from(_: Qwen4DrawShape) -> Self {
        DrawError::Qwen4DrawShape
    }
}

impl<E> From<DrawSourceError> for DrawError<E> {
    fn from(_: DrawSourceError) -> Self {
        DrawError::Qwen4DrawSource
    }
}

impl<E> From<InputError> for DrawError<E> {
    fn from(e: InputError) -> Self {
        match e {
            InputError::Qwen4DrawPosition => DrawError::Qwen4DrawPosition,
            InputError::Qwen4DrawRule => DrawError::Qwen4DrawRule,
            InputError::Qwen4DrawMask => DrawError::Qwen4DrawMask,
            InputError::Qwen4EmptyDrawMask => DrawError::Qwen4EmptyDrawMask,
        }
    }
}

impl<E> From<ArenaError> for DrawError<E> {
    fn from(e: ArenaError) -> Self {
        match e {
            ArenaError::Overflow => DrawError::Overflow,
            _ => DrawError::Qwen4DrawShape,
        }
    }
}

/// A compiled pipeline's static limits (upstream `M.Pipeline`'s
/// `maxThreads`/`simdWidth`).
pub trait DrawPipeline {
    fn max_threads(&self) -> usize;
    fn simd_width(&self) -> usize;
}

/// The compute encoder the drawer records into (upstream `M.Encoder`).
pub trait DrawEncoder {
    type Buffer;
    type Pipeline;
    fn set_pipeline(&mut self, pipeline: Self::Pipeline);
    fn set_buffer(&mut self, buffer: Self::Buffer, offset: usize, index: usize);
    fn set_bytes(&mut self, bytes: &[u8], index: usize);
    fn dispatch_threads(&mut self, grid: Size, threads: Size);
    fn dispatch_groups(&mut self, grid: Size, threads: Size);
    fn barrier(&mut self);
}

/// The device seam the drawer runs over (upstream's `M` and `B` type
/// parameters and their declarations): compile a source into a named
/// pipeline, allocate and write buffers, open a session encoder, drain and
/// read shared storage. The real Metal implementation rides the unported
/// Metal host stack.
pub trait DrawBackend {
    type Buffer: Copy;
    type Pipeline: DrawPipeline + Copy;
    type Encoder<'a>: DrawEncoder<Buffer = Self::Buffer, Pipeline = Self::Pipeline>
    where
        Self: 'a;
    type Error: std::fmt::Debug + std::fmt::Display;

    /// Whether a command session is attached (upstream `b.commands != null`).
    fn has_commands(&self) -> bool;
    /// The device id every drawn tensor must belong to.
    fn device_id(&self) -> usize;
    /// Compile one pipeline from `source` (upstream `Library.fromSource`
    /// followed by `Pipeline.init`).
    fn create_pipeline(&mut self, source: &str, name: &str) -> Result<Self::Pipeline, Self::Error>;
    /// Release one pipeline (upstream `Pipeline.deinit`).
    fn release_pipeline(&mut self, pipeline: Self::Pipeline);
    /// Allocate `bytes` (upstream `B.allocate`).
    fn allocate(&mut self, bytes: usize) -> Result<Self::Buffer, Self::Error>;
    /// Release a buffer (upstream `B.release`).
    fn release_buffer(&mut self, buffer: Self::Buffer);
    /// Write host bytes at an offset (upstream `B.write`).
    fn write(
        &mut self,
        buffer: Self::Buffer,
        offset: usize,
        bytes: &[u8],
    ) -> Result<(), Self::Error>;
    /// Wait for every queued command (upstream `B.drain`).
    fn drain(&mut self) -> Result<(), Self::Error>;
    /// Open a compute encoder on the session (upstream `commands.?.encoder`).
    fn encoder(&mut self) -> Result<Self::Encoder<'_>, Self::Error>;
    fn buffer_device_id(&self, buffer: Self::Buffer) -> usize;
    fn buffer_length(&self, buffer: Self::Buffer) -> usize;
    fn buffer_bytes(&self, buffer: Self::Buffer, offset: usize, len: usize) -> &[u8];
}

fn words_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_ne_bytes()).collect()
}

fn floats_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

/// The drawer over the generic backend (upstream metal_draw.zig:12
/// `Drawer(M, L, B)`): three pipelines, the metadata and output buffers,
/// the recorded mask/sampling/greedy dispatches and token readback.
///
/// Labelled adaptation: the backend is passed to each call instead of
/// being held through a raw pointer, so no production `unsafe` is needed.
pub struct Drawer<B: DrawBackend> {
    vocab: usize,
    rows: usize,
    words: usize,
    output: Option<B::Buffer>,
    meta: Option<B::Buffer>,
    pipes: Vec<B::Pipeline>,
}

impl<B: DrawBackend> Drawer<B> {
    /// The draw byte count (upstream `Drawer.bytes`).
    pub fn bytes(vocab: usize, rows: usize, streams: usize) -> Result<usize, Qwen4DrawShape> {
        draw_bytes(vocab, rows, streams)
    }

    /// Load the three pipelines and allocate the metadata and output
    /// buffers (upstream metal_draw.zig:26 load).
    pub fn load(
        backend: &mut B,
        vocab: usize,
        rows: usize,
        streams: usize,
    ) -> Result<Drawer<B>, DrawError<B::Error>> {
        if !backend.has_commands() {
            return Err(DrawError::Qwen4CommandSessionMissing);
        }
        draw_bytes(vocab, rows, streams).map_err(|_| DrawError::Qwen4DrawShape)?;
        let mut out = Drawer {
            vocab,
            rows,
            words: vocab.div_ceil(32),
            output: None,
            meta: None,
            pipes: Vec::with_capacity(3),
        };
        if let Err(e) = out.build(backend, rows, streams) {
            out.deinit_drained(backend);
            return Err(e);
        }
        Ok(out)
    }

    fn build(
        &mut self,
        backend: &mut B,
        rows: usize,
        streams: usize,
    ) -> Result<(), DrawError<B::Error>> {
        for (i, name) in PIPELINE_NAMES.iter().enumerate() {
            let text = source(i, REPLAY_GLUE)?;
            let pipe = backend
                .create_pipeline(&text, name)
                .map_err(DrawError::Backend)?;
            self.pipes.push(pipe);
            let min = if i < 2 { 1024 } else { 256 };
            if pipe.max_threads() < min || pipe.simd_width() != 32 {
                return Err(DrawError::Qwen4DrawThreads);
            }
        }
        let meta_bytes = rows
            .checked_mul(1 + self.words)
            .and_then(|n| n.checked_mul(4))
            .ok_or(DrawError::Qwen4DrawShape)?;
        let meta = backend.allocate(meta_bytes).map_err(DrawError::Backend)?;
        self.meta = Some(meta);
        let output_bytes = rows
            .checked_add(streams)
            .and_then(|n| n.checked_mul(4))
            .ok_or(DrawError::Qwen4DrawShape)?;
        let output = backend.allocate(output_bytes).map_err(DrawError::Backend)?;
        self.output = Some(output);
        Ok(())
    }

    /// Release the output, metadata and pipelines in upstream order
    /// (upstream metal_draw.zig:47 deinitDrained).
    pub fn deinit_drained(&mut self, backend: &mut B) {
        if let Some(output) = self.output.take() {
            backend.release_buffer(output);
        }
        if let Some(meta) = self.meta.take() {
            backend.release_buffer(meta);
        }
        for pipe in self.pipes.drain(..) {
            backend.release_pipeline(pipe);
        }
    }

    /// Wait for every queued command, then release everything (upstream
    /// metal_draw.zig:53 close); a failed drain keeps the owners.
    pub fn close(&mut self, backend: &mut B) -> Result<(), DrawError<B::Error>> {
        backend.drain().map_err(DrawError::Backend)?;
        self.deinit_drained(backend);
        Ok(())
    }

    /// Record one mask/sampling/greedy draw (upstream metal_draw.zig:57
    /// draw).
    #[allow(clippy::too_many_arguments)] // upstream's draw signature
    pub fn draw(
        &mut self,
        backend: &mut B,
        logits: &Tensor<B::Buffer>,
        offset: usize,
        positions: &[u64],
        sampling: Option<Sampling>,
        bits: &[u32],
    ) -> Result<(), DrawError<B::Error>> {
        let n = positions.len();
        let Some(output) = self.output else {
            return Err(DrawError::Qwen4DrawShape);
        };
        let Some(meta) = self.meta else {
            return Err(DrawError::Qwen4DrawShape);
        };
        let output_len = backend.buffer_length(output);
        let output_bytes = n.checked_mul(4).ok_or(DrawError::Qwen4DrawShape)?;
        if n == 0
            || n > self.rows
            || logits.rows != n
            || logits.width != self.vocab
            || logits.kind != Kind::Bf16
            || offset % 4 != 0
            || offset > output_len
            || output_bytes > output_len - offset
        {
            return Err(DrawError::Qwen4DrawShape);
        }
        let input = logits.bytes()?;
        let buffer_len = backend.buffer_length(logits.buffer);
        if backend.buffer_device_id(logits.buffer) != backend.device_id()
            || logits.offset > buffer_len
            || input > buffer_len - logits.offset
        {
            return Err(DrawError::Qwen4DrawBuffer);
        }
        if !bits.is_empty() && bits.len() != n * self.words {
            return Err(DrawError::Qwen4DrawMask);
        }
        draw_inputs::check(self.vocab, positions, sampling.as_ref(), bits)?;
        let mut pos = [0u32; 128];
        for (i, p) in positions.iter().enumerate() {
            if *p > i32::MAX as u64 {
                return Err(DrawError::Qwen4DrawPosition);
            }
            pos[i] = *p as u32;
        }
        if !bits.is_empty() {
            backend
                .write(meta, self.rows * 4, &words_bytes(bits))
                .map_err(DrawError::Backend)?;
            let mut e = backend.encoder().map_err(DrawError::Backend)?;
            e.set_pipeline(self.pipes[2]);
            e.set_buffer(logits.buffer, logits.offset, 0);
            e.set_buffer(meta, self.rows * 4, 1);
            let dims = [self.vocab as u32, self.words as u32, n as u32, 0];
            e.set_bytes(&words_bytes(&dims), 2);
            e.dispatch_threads(Size::of(self.words, n, 1), Size::of(256, 1, 1));
            e.barrier();
        }
        let active = sampling.is_some_and(|s| s.temperature > 0.0);
        if active {
            backend
                .write(meta, 0, &words_bytes(&pos[..n]))
                .map_err(DrawError::Backend)?;
        }
        let mut e = backend.encoder().map_err(DrawError::Backend)?;
        e.set_pipeline(self.pipes[usize::from(!active)]);
        e.set_buffer(logits.buffer, logits.offset, 0);
        let v = self.vocab as u32;
        if active {
            let rule = tensorfold_lanes::gpu_rule::rule(sampling.expect("active has a rule"));
            let mut seeds = [0u32; 256];
            let mut cfgs = [0f32; 512];
            let mut caps = [0u32; 128];
            for (i, cap) in caps.iter_mut().enumerate().take(n) {
                let halves = rule.seed_halves();
                seeds[2 * i] = halves[0];
                seeds[2 * i + 1] = halves[1];
                cfgs[4 * i..4 * i + 4].copy_from_slice(&rule.cfg());
                *cap = rule.top_k;
            }
            e.set_bytes(&words_bytes(&seeds[..2 * n]), 1);
            e.set_buffer(meta, 0, 2);
            e.set_bytes(&floats_bytes(&cfgs[..4 * n]), 3);
            e.set_bytes(&words_bytes(&caps[..n]), 4);
            e.set_buffer(output, offset, 5);
            e.set_buffer(output, offset, 6);
            e.set_bytes(&v.to_ne_bytes(), 7);
        } else {
            e.set_buffer(output, offset, 1);
            e.set_bytes(&v.to_ne_bytes(), 2);
        }
        e.dispatch_groups(Size::of(n, 1, 1), Size::of(1024, 1, 1));
        e.barrier();
        Ok(())
    }

    /// Drain and copy token IDs out of the output buffer (upstream
    /// metal_draw.zig:110 read).
    pub fn read(
        &mut self,
        backend: &mut B,
        offset: usize,
        out: &mut [u32],
    ) -> Result<(), DrawError<B::Error>> {
        let Some(output) = self.output else {
            return Err(DrawError::Qwen4DrawShape);
        };
        let output_len = backend.buffer_length(output);
        let need = out.len().checked_mul(4).ok_or(DrawError::Qwen4DrawBuffer)?;
        if offset % 4 != 0 || offset > output_len || need > output_len - offset {
            return Err(DrawError::Qwen4DrawBuffer);
        }
        backend.drain().map_err(DrawError::Backend)?;
        let bytes = backend.buffer_bytes(output, offset, need);
        for (i, token) in out.iter_mut().enumerate() {
            *token = u32::from_ne_bytes(bytes[i * 4..][..4].try_into().expect("4 bytes"));
            if *token >= self.vocab as u32 {
                return Err(DrawError::Qwen4DrawToken);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_draw_bytes_cover_the_metadata_and_the_rows_plus_the_streams() {
        // upstream's mapped_admission_test.zig exercises drawBytes; this walk pins the formula and refusals
        assert_eq!(draw_bytes(32, 4, 2), Ok((4 * (1 + 1) + (4 + 2)) * 4));
        assert_eq!(draw_bytes(33, 1, 1), Ok(((1 + 2) + 2) * 4));
        assert_eq!(draw_bytes(0, 1, 1), Err(Qwen4DrawShape));
        assert_eq!(draw_bytes(1, 0, 1), Err(Qwen4DrawShape));
        assert_eq!(draw_bytes(1, 129, 1), Err(Qwen4DrawShape));
        assert_eq!(draw_bytes(1, 1, 129), Err(Qwen4DrawShape));
        assert_eq!(draw_bytes(u32::MAX as usize, 2, 1), Err(Qwen4DrawShape));
    }

    #[test]
    fn the_draw_sources_carry_the_three_kernels_and_refuse_other_indices() {
        let first = source(0, REPLAY_GLUE).unwrap();
        assert!(first.contains("tf_sample_full"));
        let second = source(1, REPLAY_GLUE).unwrap();
        assert!(second.starts_with("#include <metal_stdlib>\nusing namespace metal;\n"));
        assert!(second.contains("kernel void fz_argmax("));
        assert!(!second.contains("fz_argmax_ids"));
        let third = source(2, REPLAY_GLUE).unwrap();
        assert!(third.contains("tf_grammar_mask"));
        assert_eq!(
            source(3, REPLAY_GLUE),
            Err(DrawSourceError::Qwen4DrawSource)
        );
        assert_eq!(
            source(1, "no argmax here"),
            Err(DrawSourceError::Qwen4DrawSource)
        );
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum MockError {
        PlantedDrawPipeline,
        PlantedDrawDrain,
        BadSymbol,
        NoCommands,
    }

    impl std::fmt::Display for MockError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(match self {
                MockError::PlantedDrawPipeline => "PlantedDrawPipeline",
                MockError::PlantedDrawDrain => "PlantedDrawDrain",
                MockError::BadSymbol => "BadSymbol",
                MockError::NoCommands => "NoCommands",
            })
        }
    }

    impl std::error::Error for MockError {}

    struct MockSession;

    #[derive(Clone, Copy)]
    struct MockPipeline {
        index: usize,
    }

    impl DrawPipeline for MockPipeline {
        fn max_threads(&self) -> usize {
            if self.index == 2 { 256 } else { 1024 }
        }
        fn simd_width(&self) -> usize {
            32
        }
    }

    struct MockBackend {
        commands: Option<MockSession>,
        buffers: Vec<Vec<u8>>,
        held: usize,
        fail_drain: bool,
        writes: usize,
        pipes: usize,
        fail_pipe: Option<usize>,
        calls: usize,
        selected: usize,
        views: [Option<(usize, usize)>; 8],
        inline_bytes: [[u8; 4096]; 8],
        sizes: [usize; 8],
        positions: [[u32; 2]; 2],
        samples: usize,
    }

    impl MockBackend {
        fn new(commands: bool) -> MockBackend {
            MockBackend {
                commands: if commands { Some(MockSession) } else { None },
                buffers: Vec::new(),
                held: 0,
                fail_drain: false,
                writes: 0,
                pipes: 0,
                fail_pipe: None,
                calls: 0,
                selected: 0,
                views: [None; 8],
                inline_bytes: [[0u8; 4096]; 8],
                sizes: [0usize; 8],
                positions: [[0u32; 2]; 2],
                samples: 0,
            }
        }

        fn word_at(&self, buffer: usize, offset: usize) -> u32 {
            u32::from_ne_bytes(
                self.buffers[buffer][offset..offset + 4]
                    .try_into()
                    .expect("4 bytes"),
            )
        }
    }

    struct MockEncoder<'a> {
        b: &'a mut MockBackend,
    }

    impl DrawEncoder for MockEncoder<'_> {
        type Buffer = usize;
        type Pipeline = MockPipeline;

        fn set_pipeline(&mut self, pipe: MockPipeline) {
            self.b.selected = pipe.index;
            self.b.calls += 1;
        }

        fn set_buffer(&mut self, buffer: usize, offset: usize, index: usize) {
            self.b.views[index] = Some((buffer, offset));
            self.b.calls += 1;
        }

        fn set_bytes(&mut self, bytes: &[u8], index: usize) {
            self.b.inline_bytes[index][..bytes.len()].copy_from_slice(bytes);
            self.b.sizes[index] = bytes.len();
            self.b.calls += 1;
        }

        fn dispatch_threads(&mut self, grid: Size, threads: Size) {
            assert!(
                self.b.selected == 2 && grid.width == 2 && grid.height == 2 && threads.width == 256
            );
            self.b.calls += 1;
        }

        fn dispatch_groups(&mut self, grid: Size, threads: Size) {
            assert!(grid.width == 2 && grid.height == 1 && threads.width == 1024);
            if self.b.selected == 0 {
                let rule = tensorfold_lanes::gpu_rule::rule(Sampling {
                    seed: 0x0123_4567_89ab_cdef,
                    temperature: 0.5,
                    top_k: 7,
                    top_p: 0.75,
                    min_p: 0.125,
                });
                assert!(self.b.sizes[1] == 16 && self.b.sizes[3] == 32 && self.b.sizes[4] == 8);
                assert_eq!(
                    u32::from_ne_bytes(self.b.inline_bytes[1][0..4].try_into().unwrap()),
                    rule.seed_halves()[0]
                );
                assert_eq!(
                    f32::from_ne_bytes(self.b.inline_bytes[3][0..4].try_into().unwrap()),
                    rule.inv_t
                );
                assert_eq!(
                    f32::from_ne_bytes(self.b.inline_bytes[3][12..16].try_into().unwrap()),
                    rule.min_log
                );
                assert_eq!(
                    u32::from_ne_bytes(self.b.inline_bytes[4][0..4].try_into().unwrap()),
                    7
                );
                let (buf, off) = self.b.views[2].expect("meta view");
                for r in 0..2 {
                    self.b.positions[self.b.samples][r] = self.b.word_at(buf, off + 4 * r);
                }
                self.b.samples += 1;
            }
            let (buf, off) =
                self.b.views[if self.b.selected == 0 { 5 } else { 1 }].expect("output view");
            for r in 0..grid.width {
                self.b.buffers[buf][off + 4 * r..][..4]
                    .copy_from_slice(&((5 + r) as u32).to_le_bytes());
            }
            self.b.calls += 1;
        }

        fn barrier(&mut self) {
            self.b.calls += 1;
        }
    }

    impl DrawBackend for MockBackend {
        type Buffer = usize;
        type Pipeline = MockPipeline;
        type Encoder<'a> = MockEncoder<'a>;
        type Error = MockError;

        fn has_commands(&self) -> bool {
            self.commands.is_some()
        }

        fn device_id(&self) -> usize {
            1
        }

        fn create_pipeline(&mut self, source: &str, name: &str) -> Result<MockPipeline, MockError> {
            for (i, n) in PIPELINE_NAMES.iter().enumerate() {
                if *n == name {
                    if self.fail_pipe == Some(i) {
                        return Err(MockError::PlantedDrawPipeline);
                    }
                    if !source.contains(name) {
                        return Err(MockError::BadSymbol);
                    }
                    self.pipes += 1;
                    return Ok(MockPipeline { index: i });
                }
            }
            Err(MockError::BadSymbol)
        }

        fn release_pipeline(&mut self, _pipeline: MockPipeline) {
            self.pipes -= 1;
        }

        fn allocate(&mut self, bytes: usize) -> Result<usize, MockError> {
            self.held += bytes;
            self.buffers.push(vec![0u8; bytes]);
            Ok(self.buffers.len() - 1)
        }

        fn release_buffer(&mut self, buffer: usize) {
            self.held -= self.buffers[buffer].len();
        }

        fn write(&mut self, buffer: usize, offset: usize, bytes: &[u8]) -> Result<(), MockError> {
            self.buffers[buffer][offset..offset + bytes.len()].copy_from_slice(bytes);
            self.writes += 1;
            Ok(())
        }

        fn drain(&mut self) -> Result<(), MockError> {
            if self.fail_drain {
                return Err(MockError::PlantedDrawDrain);
            }
            Ok(())
        }

        fn encoder(&mut self) -> Result<MockEncoder<'_>, MockError> {
            if self.commands.is_none() {
                return Err(MockError::NoCommands);
            }
            Ok(MockEncoder { b: self })
        }

        fn buffer_device_id(&self, _buffer: usize) -> usize {
            1
        }

        fn buffer_length(&self, buffer: usize) -> usize {
            self.buffers[buffer].len()
        }

        fn buffer_bytes(&self, buffer: usize, offset: usize, len: usize) -> &[u8] {
            &self.buffers[buffer][offset..offset + len]
        }
    }

    #[test]
    fn the_drawer_recording_keeps_rules_positions_offsets_masks_and_failed_drain_ownership() {
        // upstream draw_recording_test.zig:139's test
        let mut backend = MockBackend::new(true);
        assert_eq!(backend.pipes, 0);
        let input = backend.allocate(16 + 2 * 33 * 2).unwrap();
        let input_len = backend.buffers[input].len();
        let tensor: Tensor<usize> = Tensor {
            buffer: input,
            offset: 16,
            rows: 2,
            width: 33,
            kind: Kind::Bf16,
            allocation_bytes: 0,
        };
        let mut d = Drawer::load(&mut backend, 33, 4, 2).unwrap();
        let rule = Sampling {
            seed: 0x0123_4567_89ab_cdef,
            temperature: 0.5,
            top_k: 7,
            top_p: 0.75,
            min_p: 0.125,
        };
        d.draw(
            &mut backend,
            &tensor,
            16,
            &[7, 19],
            Some(rule),
            &[0xffff_ffff, 1, 0xffff_ffff, 1],
        )
        .unwrap();
        d.draw(&mut backend, &tensor, 0, &[2, 3], Some(rule), &[])
            .unwrap();
        assert_eq!(backend.positions[0], [7, 19]);
        assert_eq!(backend.positions[1], [2, 3]);
        let calls = backend.calls;
        let writes = backend.writes;
        assert!(matches!(
            d.draw(&mut backend, &tensor, 0, &[0, 1], Some(rule), &[]),
            Err(DrawError::Qwen4DrawPosition)
        ));
        assert!(matches!(
            d.draw(&mut backend, &tensor, 0, &[1, 2], Some(rule), &[0, 2, 0, 2]),
            Err(DrawError::Qwen4EmptyDrawMask)
        ));
        assert_eq!(backend.calls, calls);
        assert_eq!(backend.writes, writes);
        d.draw(&mut backend, &tensor, 16, &[7, 19], None, &[])
            .unwrap();
        let mut ids = [0u32; 2];
        d.read(&mut backend, 16, &mut ids).unwrap();
        assert_eq!(ids, [5, 6]);
        let held = backend.held;
        backend.fail_drain = true;
        assert!(matches!(
            d.close(&mut backend),
            Err(DrawError::Backend(MockError::PlantedDrawDrain))
        ));
        assert_eq!(backend.held, held);
        assert_eq!(backend.pipes, 3);
        backend.fail_drain = false;
        d.close(&mut backend).unwrap();
        assert_eq!(backend.pipes, 0);
        for i in 0..3 {
            backend.fail_pipe = Some(i);
            assert!(matches!(
                Drawer::load(&mut backend, 33, 4, 2),
                Err(DrawError::Backend(MockError::PlantedDrawPipeline))
            ));
            assert_eq!(backend.held, input_len);
            assert_eq!(backend.pipes, 0);
        }
        backend.fail_pipe = None;
        backend.commands = None;
        assert!(matches!(
            Drawer::load(&mut backend, 33, 4, 2),
            Err(DrawError::Qwen4CommandSessionMissing)
        ));
    }
}
