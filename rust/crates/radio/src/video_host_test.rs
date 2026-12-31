//! Mirrors the host-boundary walks of `zig/src/families/radio/video_test.zig`
//! (tower geometry, prompt spans, row allocation, 721-row sampling) that were
//! not covered by the earlier `video.rs`/`rows.rs` port. The allocation-failure
//! sweep (`video_test.zig:68`) is excluded: Rust has no failing allocator.

use tensorfold_core::picture;

use crate::config::Config;
use crate::image::{self, VideoGridError};
use crate::rows::{self, PromptImage, RowsError};
use crate::tower_host;
use crate::video::{self, Error as VideoError, Prepared, Sink, Source};

/// Upstream `video_test.zig:5  pub const cfg`.
fn cfg() -> Config {
    Config {
        hidden: 1280,
        layers: 32,
        heads: 16,
        ffn: 5120,
        eps: 1e-6,
        patch: 16,
        prefix: 10,
        side: 128,
        projector_hidden: 20480,
        text_hidden: 4096,
        final_norm: false,
        mean: [0.5, 0.5, 0.5],
        std: [0.25, 0.25, 0.25],
        min_patches: 1024,
        max_patches: 13312,
        max_model_len: 16384,
        image_token: 18,
        video_temporal: 2,
        video_target_patches: 1024,
    }
}

struct Fake {
    calls: std::cell::Cell<usize>,
    frames: u64,
    rate_num: u64,
    rate_den: u64,
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl Fake {
    fn new() -> Self {
        Fake {
            calls: std::cell::Cell::new(0),
            frames: 30,
            rate_num: 30,
            rate_den: 1,
            width: 64,
            height: 48,
            pixels: vec![1u8; 64 * 721 * 3],
        }
    }
}

impl Source for Fake {
    fn frames(&self) -> u64 {
        self.frames
    }
    fn rate_num(&self) -> u64 {
        self.rate_num
    }
    fn rate_den(&self) -> u64 {
        self.rate_den
    }
    fn width(&self) -> u32 {
        self.width
    }
    fn height(&self) -> u32 {
        self.height
    }
    fn decode(&self, indices: &[u32], sink: &mut dyn Sink) -> Result<(), VideoError> {
        self.calls.set(self.calls.get() + 1);
        let n = self.width as usize * self.height as usize * 3;
        for (k, _) in indices.iter().enumerate() {
            sink.take(
                k,
                &self.pixels[..n],
                self.width,
                self.height,
                self.width as usize * 3,
            )?;
        }
        Ok(())
    }
}

/// Mirrors video_test.zig:35 "tower geometry rejects huge products before CUDA access".
#[test]
fn tower_geometry_rejects_huge_products_before_cuda_access() {
    let c = cfg();
    assert_eq!(
        tower_host::features_geometry(&c, 0xffff_ffff, 0xffff_ffff, 1, 0),
        Err(tower_host::Error::ImageShape)
    );
}

/// Mirrors video_test.zig:40 "prompt spans refuse overflow before any device use".
#[test]
fn prompt_spans_refuse_overflow_before_any_device_use() {
    let bad = [PromptImage {
        at: 0xffff_ffff,
        tokens: 2,
    }];
    assert_eq!(
        rows::plan(&bad, 0).map(|_| ()),
        Err(rows::Error::ImageSpans)
    );
}

/// Mirrors video_test.zig:44 "row allocation products refuse before touching an undefined driver".
#[test]
fn row_allocation_products_refuse_before_touching_an_undefined_driver() {
    assert_eq!(rows::buffer_bytes(2, usize::MAX), Err(RowsError::ImageRows));
    assert_eq!(rows::buffer_bytes(0, 1), Err(RowsError::ImageRows));
    assert_eq!(rows::buffer_bytes(1, 0), Err(RowsError::ImageRows));
    assert_eq!(rows::buffer_bytes(3, 1280), Ok(3 * 1280 * 2));
}

/// Mirrors the 721-row tail of video_test.zig:95 "source frame dimension duration and
/// sampling cap endpoint controls".
#[test]
fn source_721_row_limit_samples_at_1fps_and_keeps_64_groups() {
    let mut c = cfg();
    c.patch = 1;
    c.video_target_patches = 4;
    let mut f = Fake::new();
    f.rate_num = 1;
    f.frames = 3601;
    assert_eq!(
        video::prepare(&c, &f, 512, 256).map(|_: Prepared| ()),
        Err(VideoError::VideoTooLarge)
    );
    f.frames = 3600;
    let small = video::prepare(&c, &f, 512, 256).unwrap();
    assert_eq!(small.groups.len(), 128);
    f.height = 721;
    let large = video::prepare(&c, &f, 512, 256).unwrap();
    assert_eq!(large.groups.len(), 64);
    let mut huge = c.clone();
    huge.patch = usize::MAX;
    assert_eq!(
        video::prepare(&huge, &f, 512, 256).map(|_: Prepared| ()),
        Err(VideoError::VideoTooLarge)
    );
    assert_eq!(
        image::grid_video(&c, u64::MAX, u64::MAX),
        Err(VideoGridError::VideoTooLarge)
    );
    // Port-added: the pixel bound of the tower geometry is the one refusal upstream leaves
    // to `features`; picture limits are not touched by the video preparer.
    assert!(picture::fits(64, 721).is_ok());
    assert_eq!(
        tower_host::features_geometry(&c, 2, 2, 1, 0),
        Err(tower_host::Error::ImageShape)
    );
}
