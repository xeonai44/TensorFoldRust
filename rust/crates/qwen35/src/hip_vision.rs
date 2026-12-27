//! Qwen 3.5's HIP image admission: limits, scratch bytes, layout/placeholder
//! planning and config reading, without device work.
//!
//! Host subset of `zig/src/families/qwen3_5/backend/hip/engine/vision.zig`
//! (266 lines) and its pure host tests. The shared `qwen_vl` config/grid and
//! `qwen_hip_vision` host tables live in `tensorfold-qwen27` in this port;
//! the vision tower, device request buffers and cancellation paths stay
//! device-bound gaps.

use std::path::Path;

use tensorfold_core::qwen_vl_rope::{Ids, Image as RopeImage, Layout};
use tensorfold_engine::vision::{declared, VisionOpen};
use tensorfold_lanes::stream::Image;
use tensorfold_qwen27::qwen_hip_vision::{self as shared, Grid};
use tensorfold_qwen27::qwen_vl::geometry::{self, Prepared};
use tensorfold_qwen27::qwen_vl::Config;

pub use tensorfold_qwen27::qwen_vl::geometry::problem;
pub use tensorfold_qwen27::qwen_vl::geometry::Prepared as VisionPrepared;

/// The largest patch grid (`shared.max_patches`).
pub const MAX_PATCHES: usize = shared::MAX_PATCHES;
/// Images a request may hold (`vision.zig` checks the 64-image bound).
pub const MAX_IMAGES: u32 = 64;

/// Why a vision config, limit, image or layout was refused (`vision.zig`'s
/// error set plus the shared table errors).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionError {
    NoQwenVision,
    UnsupportedQwenVision,
    VisionConfig,
    Io,
    BadImageLimits,
    TooManyImages,
    ImageTokensExceeded,
    BadImagePlaceholders,
    BadImageGrid,
    BadImagePatches,
    VisionWeightSize,
    ArenaExhausted,
    Aliasing,
    VisionShape,
    Geometry(geometry::Error),
}

impl std::fmt::Display for VisionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            VisionError::NoQwenVision => "NoQwenVision",
            VisionError::UnsupportedQwenVision => "UnsupportedQwenVision",
            VisionError::VisionConfig => "VisionConfig",
            VisionError::Io => "Io",
            VisionError::BadImageLimits => "BadImageLimits",
            VisionError::TooManyImages => "TooManyImages",
            VisionError::ImageTokensExceeded => "ImageTokensExceeded",
            VisionError::BadImagePlaceholders => "BadImagePlaceholders",
            VisionError::BadImageGrid => "BadImageGrid",
            VisionError::BadImagePatches => "BadImagePatches",
            VisionError::VisionWeightSize => "VisionWeightSize",
            VisionError::ArenaExhausted => "ArenaExhausted",
            VisionError::Aliasing => "Aliasing",
            VisionError::VisionShape => "VisionShape",
            VisionError::Geometry(e) => return write!(f, "{e}"),
        })
    }
}

impl std::error::Error for VisionError {}

impl From<shared::Error> for VisionError {
    fn from(e: shared::Error) -> VisionError {
        match e {
            shared::Error::UnsupportedQwenVision => VisionError::UnsupportedQwenVision,
            shared::Error::BadImageGrid => VisionError::BadImageGrid,
            shared::Error::BadImagePatches => VisionError::BadImagePatches,
            shared::Error::VisionWeightSize => VisionError::VisionWeightSize,
            shared::Error::ArenaExhausted => VisionError::ArenaExhausted,
            shared::Error::Aliasing => VisionError::Aliasing,
            shared::Error::VisionShape => VisionError::VisionShape,
        }
    }
}

fn read(dir: &Path, name: &str) -> Result<Option<String>, VisionError> {
    use std::io::Read;
    let path = dir.join(name);
    let file = match std::fs::File::open(&path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(VisionError::Io),
    };
    let mut bytes = Vec::new();
    // `readFileAlloc(... .limited(16 << 20))`: refuse past the limit without
    // reading the whole file into memory.
    if file
        .take((16u64 << 20) + 1)
        .read_to_end(&mut bytes)
        .is_err()
        || bytes.len() > (16 << 20)
    {
        return Err(VisionError::Io);
    }
    String::from_utf8(bytes)
        .map(Some)
        .map_err(|_| VisionError::VisionConfig)
}

/// Read `dir`'s vision config: `config.json`, then the optional
/// `preprocessor_config.json` and `processor_config.json`.
///
/// Upstream: `vision.zig:22  pub fn config`.
///
/// # Errors
/// [`VisionError::NoQwenVision`] when no vision_config is absent or null;
/// [`VisionError::UnsupportedQwenVision`] when declared but the parser yields
/// none; [`VisionError::VisionConfig`]/[`VisionError::Io`] on read/parse
/// failure (all non-`NotFound` I/O refusals map to [`VisionError::Io`]).
pub fn config_from_dir(dir: &Path) -> Result<Config, VisionError> {
    let Some(config) = read(dir, "config.json")? else {
        return Err(VisionError::NoQwenVision);
    };
    if !declared(config.as_bytes()) {
        return Err(VisionError::NoQwenVision);
    }
    let pre = read(dir, "preprocessor_config.json")?;
    let proc = read(dir, "processor_config.json")?;
    // a declared vision_config the parser cannot read is a broken tower, not a text checkpoint
    match Config::parse(&config, pre.as_deref(), proc.as_deref())
        .map_err(|_| VisionError::VisionConfig)?
    {
        Some(c) => Ok(c),
        None => Err(VisionError::UnsupportedQwenVision),
    }
}

/// Aggregate image tokens also bound each independently encoded image;
/// scratch is fixed at open (`vision.zig:33  pub fn patchCapacity`).
///
/// # Errors
/// [`VisionError::BadImageLimits`] for zero/oversized limits.
pub fn patch_capacity(limits: &VisionOpen) -> Result<usize, VisionError> {
    let cap = limits.image_tokens as usize;
    if cap == 0 || cap > MAX_PATCHES / 4 || limits.max_images == 0 || limits.max_images > MAX_IMAGES {
        return Err(VisionError::BadImageLimits);
    }
    Ok(cap * 4)
}

/// Fixed weights plus the scratch capacity (`vision.zig:38  pub fn bytes`).
///
/// # Errors
/// [`VisionError::BadImageLimits`] from [`patch_capacity`] or the shared
/// table refusals.
pub fn bytes(c: &Config, limits: &VisionOpen) -> Result<usize, VisionError> {
    let capacity = patch_capacity(limits)?;
    Ok(shared::weight_bytes(c)? + shared::scratch_bytes(c, capacity)?)
}

/// Request-scoped image features and M-RoPE positions
/// (`vision.zig:62  pub fn laneBytes`).
#[must_use]
pub fn lane_bytes(c: &Config, limits: &VisionOpen, capacity: usize) -> usize {
    limits.image_tokens as usize * c.out_hidden as usize * 2 + capacity * 3 * 4
}

/// Bytes to patches with a plain caller-supplied token cap (`vision.zig:58
/// Vision.prepare`'s geometry call without the limit clamp).
///
/// # Errors
/// [`VisionError::Geometry`] from the decoder, a zero token budget or the
/// aspect bound.
pub fn prepare_cap(
    bytes: &[u8],
    c: &Config,
    max_tokens: u32,
) -> Result<Prepared, VisionError> {
    geometry::prepare(bytes, c, max_tokens).map_err(VisionError::Geometry)
}

/// The request's `max_tokens` clamped by the configured image limit and the
/// tower's patch bound, then prepared (`vision.zig:58  Vision.prepare`).
///
/// # Errors
/// [`VisionError::Geometry`] from the decoder, a zero token budget or the
/// aspect bound.
pub fn prepare(
    bytes: &[u8],
    c: &Config,
    limits: &VisionOpen,
    max_tokens: u32,
) -> Result<Prepared, VisionError> {
    let cap = max_tokens
        .min(limits.image_tokens)
        .min((MAX_PATCHES / 4) as u32);
    prepare_cap(bytes, c, cap)
}

/// Validate host inputs before any device allocation or image launch
/// (`vision.zig:123  pub fn plan`).
///
/// # Errors
/// [`VisionError::TooManyImages`], [`VisionError::BadImagePlaceholders`],
/// [`VisionError::ImageTokensExceeded`], [`VisionError::BadImageGrid`] or
/// [`VisionError::BadImagePatches`].
pub fn plan(
    c: &Config,
    limits: &VisionOpen,
    images: &[Image<'_>],
    prompt: &[u32],
) -> Result<Layout, VisionError> {
    if images.len() > limits.max_images as usize {
        return Err(VisionError::TooManyImages);
    }
    let rope_images: Vec<RopeImage> = images
        .iter()
        .map(|im| RopeImage {
            at: im.at,
            gh: im.gh,
            gw: im.gw,
            tokens: im.tokens,
        })
        .collect();
    let layout = Layout::init(
        prompt,
        &rope_images,
        Ids {
            start: c.vision_start,
            image: c.image_token,
            end: c.vision_end,
        },
        c.merge,
    )
    .map_err(|_| VisionError::BadImagePlaceholders)?;
    let mut count: usize = 0;
    for im in images {
        shared::rows_of(
            &[Grid {
                h: im.gh,
                w: im.gw,
            }],
            im.pixels.len(),
        )?;
        count += im.tokens as usize;
        if count > limits.image_tokens as usize {
            return Err(VisionError::ImageTokensExceeded);
        }
    }
    for (p, &id) in prompt.iter().enumerate() {
        if id == c.image_token && !layout.holds(p as u32, 1) {
            return Err(VisionError::BadImagePlaceholders);
        }
    }
    Ok(layout)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIGHTON_0_8B: &str = include_str!("../fixtures/lighton-ocr-0.8b.json");
    const LIGHTON_4B: &str = include_str!("../fixtures/lighton-ocr-4b.json");

    fn cfg(json: &str) -> Config {
        Config::parse(json, None, None)
            .expect("parse")
            .expect("vision config")
    }

    fn image(pixels: &[f32]) -> Image<'_> {
        Image {
            pixels,
            gh: 4,
            gw: 6,
            at: 2,
            tokens: 6,
            content_size: None,
            hash: 0,
        }
    }

    /// Mirrors `vision.zig:136` test "Qwen HIP image admission checks layouts,
    /// limits and orphan placeholders before device use" (host inputs adapted
    /// to the Rust `Image` record).
    #[test]
    fn hip_vision_image_admission_checks_layouts_limits_and_placeholders() {
        let c = cfg(LIGHTON_0_8B);
        let prompt = [
            7,
            c.vision_start,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_token,
            c.vision_end,
            9,
        ];
        let pixels = vec![0f32; 24 * shared::PATCH_WIDTH];
        let im = image(&pixels);
        let l = plan(&c, &VisionOpen::default(), &[im], &prompt).expect("plan");
        assert_eq!(-3, l.shift);
        assert_eq!([7, 7, 7], l.position(10));
        assert_eq!(
            Err(VisionError::ImageTokensExceeded),
            plan(
                &c,
                &VisionOpen {
                    image_tokens: 5,
                    ..VisionOpen::default()
                },
                &[im],
                &prompt
            )
        );
        assert_eq!(
            Err(VisionError::TooManyImages),
            plan(
                &c,
                &VisionOpen {
                    max_images: 0,
                    ..VisionOpen::default()
                },
                &[im],
                &prompt
            )
        );
        assert_eq!(
            Err(VisionError::BadImagePlaceholders),
            plan(&c, &VisionOpen::default(), &[], &prompt)
        );
        let mut bad = im;
        bad.pixels = &pixels[..1];
        assert_eq!(
            Err(VisionError::BadImagePatches),
            plan(&c, &VisionOpen::default(), &[bad], &prompt)
        );
    }

    /// Mirrors `vision.zig:232` test "Qwen HIP vision scratch is bounded by
    /// checked configured image tokens".
    #[test]
    fn hip_vision_patch_capacity_checks_limits() {
        assert_eq!(MAX_PATCHES, patch_capacity(&VisionOpen::default()).unwrap());
        let one = VisionOpen {
            image_tokens: 196,
            max_images: 1,
            ..VisionOpen::default()
        };
        assert_eq!(784, patch_capacity(&one).unwrap());
        let sixty_four = VisionOpen {
            image_tokens: 196,
            max_images: 64,
            ..VisionOpen::default()
        };
        assert_eq!(784, patch_capacity(&sixty_four).unwrap());
        for bad in [
            VisionOpen {
                image_tokens: 0,
                ..VisionOpen::default()
            },
            VisionOpen {
                image_tokens: 4097,
                ..VisionOpen::default()
            },
            VisionOpen {
                max_images: 0,
                ..VisionOpen::default()
            },
            VisionOpen {
                max_images: 65,
                ..VisionOpen::default()
            },
        ] {
            assert_eq!(Err(VisionError::BadImageLimits), patch_capacity(&bad));
        }
    }

    /// Mirrors `vision.zig:242` test "Qwen HIP vision memory matches fixed
    /// weights and receipt/default scratch extents".
    #[test]
    fn hip_vision_bytes_match_receipt_and_default_scratch() {
        for (json, receipt, default) in [
            (LIGHTON_0_8B, 426_487_808usize, 906_343_680usize),
            (LIGHTON_4B, 1_365_398_528, 1_989_024_000),
        ] {
            let c = cfg(json);
            let one = VisionOpen {
                image_tokens: 196,
                max_images: 1,
                ..VisionOpen::default()
            };
            assert_eq!(receipt, bytes(&c, &one).unwrap());
            assert_eq!(default, bytes(&c, &VisionOpen::default()).unwrap());
            assert_eq!(
                bytes(&c, &VisionOpen::default()).unwrap(),
                shared::weight_bytes(&c).unwrap() + shared::scratch_bytes(&c, MAX_PATCHES).unwrap()
            );
            assert_eq!(
                Err(VisionError::BadImageLimits),
                bytes(
                    &c,
                    &VisionOpen {
                        image_tokens: 4097,
                        ..VisionOpen::default()
                    }
                )
            );
            let capacity = patch_capacity(&one).unwrap();
            assert_eq!(
                196 * c.out_hidden as usize * 2 + capacity * 3 * 4,
                lane_bytes(&c, &one, capacity)
            );
        }
    }

    /// Mirrors `vision.zig:257` test "--vision on a checkpoint without a
    /// vision_config is refused by name before the HIP runtime opens"'s host
    /// config-reading half (the `Engine.load` device gate stays a gap).
    #[test]
    fn hip_vision_config_refuses_checkpoint_without_vision_config() {
        let dir = std::env::temp_dir().join(format!(
            "tf-qwen35-vision-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), br#"{"model_type":"qwen3_5"}"#).unwrap();
        assert_eq!(Err(VisionError::NoQwenVision), config_from_dir(&dir));
        std::fs::write(dir.join("config.json"), LIGHTON_0_8B).unwrap();
        let c = config_from_dir(&dir).expect("fixture config reads");
        assert_eq!(768, c.hidden);
        let _ = std::fs::remove_dir_all(&dir);
    }
/// Port-added: the prepare cap clamps to limits/tower bound, maps decoder
/// refusals into `VisionError::Geometry`, and matches the raw-cap call on a
/// valid PNG (successful geometry is also covered by
/// `qwen27::qwen_vl::geometry`'s mirrored tests).
#[test]
fn hip_vision_prepare_limits_clamp_and_error_mapping() {
    const PNG16: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 16, 0, 0, 0, 16, 8,
        2, 0, 0, 0, 144, 145, 104, 54, 0, 0, 0, 20, 73, 68, 65, 84, 120, 156, 99, 104, 32, 17, 48,
        140, 106, 24, 213, 48, 124, 53, 0, 0, 37, 132, 128, 16, 108, 187, 22, 244, 0, 0, 0, 0, 73,
        69, 78, 68, 174, 66, 96, 130,
    ];
    let c = cfg(LIGHTON_0_8B);
    let limits = VisionOpen {
        image_tokens: 196,
        max_images: 1,
        ..VisionOpen::default()
    };
    assert_eq!(
        Err(VisionError::Geometry(geometry::Error::Picture(
            tensorfold_core::picture::Error::Invalid
        ))),
        prepare(b"not png", &c, &limits, 1000)
    );
    let capped = prepare(PNG16, &c, &limits, 1_000_000).expect("capped");
    let raw = prepare_cap(PNG16, &c, 196).expect("raw");
    assert_eq!(raw, capped);
    let tight = prepare(PNG16, &c, &limits, 10).expect("tight");
    assert_eq!(prepare_cap(PNG16, &c, 10).expect("raw tight"), tight);
    let max = VisionOpen {
        image_tokens: (MAX_PATCHES / 4) as u32,
        max_images: 1,
        ..VisionOpen::default()
    };
    assert_eq!(
        prepare_cap(PNG16, &c, (MAX_PATCHES / 4) as u32).expect("raw max"),
        prepare(PNG16, &c, &max, u32::MAX).expect("max clamp")
    );
    assert_eq!(
        Some("its longer side is more than 200 times its shorter side"),
        problem(&geometry::Error::AspectRatio)
    );
}

}

