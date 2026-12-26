//! Inkling 2's routed-expert stored projections for the shared weights loader:
//! NVFP4/MXFP8 codes and scales, uploaded into the loader's arena without a
//! repack.
//!
//! Port of the host loader slice of `zig/src/families/inkling2/modelopt.zig`.

use crate::nvfp4_dense::DType;
use crate::weights::{Buffer, Checkpoint, Error, Loader};

/// The stored expert format (modelopt.zig:6 Format).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum Format {
    #[default]
    Nvfp4 = 0,
    Mxfp8 = 1,
}

pub const MAX_SLOTS: usize = 32;
pub const MAX_EXPERTS: usize = 512;

/// One expert matrix's device addresses and shape (modelopt.zig:10 Projection).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Projection {
    pub codes: u64,
    pub scales: u64,
    pub amax: u64,
    pub denominator: u64,
    pub n: u32,
    pub k: u32,
}

/// One physical layer's expert table (modelopt.zig:19 Layer).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layer {
    pub format: Format,
    pub experts: u32,
    pub w13: Projection,
    pub w2: Projection,
}

/// `loadProjection`: expect one projection's codes, scales and (NVFP4 only)
/// amax and denominator, uploading each into the arena.
///
/// Upstream: `modelopt.zig:190  fn loadProjection`.
///
/// # Errors
/// The checkpoint's missing/tensor refusal, or the arena's overflow/upload
/// error.
#[allow(clippy::too_many_arguments)]
pub fn load_projection<B: Buffer>(
    loader: &mut Loader<'_, B>,
    ck: &mut Checkpoint,
    prefix: &str,
    name: &str,
    format: Format,
    count: usize,
    n: usize,
    k: usize,
) -> Result<Projection, Error> {
    let weight_name = format!("{prefix}{name}_weight");
    let scale_name = format!("{prefix}{name}_weight_scale");
    let (w, scales) = match format {
        Format::Nvfp4 => {
            let bytes = ck.expect(&weight_name, DType::U8, &[count, n, k / 2])?;
            let w = loader.put(bytes)?;
            let bytes = ck.expect(&scale_name, DType::F8E4M3, &[count, n, k / 16])?;
            (w, loader.put(bytes)?)
        }
        Format::Mxfp8 => {
            let bytes = ck.expect(&weight_name, DType::F8E4M3, &[count, n, k])?;
            let w = loader.put(bytes)?;
            let bytes = ck.expect(&scale_name, DType::U8, &[count, n, k / 32])?;
            (w, loader.put(bytes)?)
        }
    };
    let mut p = Projection {
        codes: w,
        scales,
        amax: 0,
        denominator: 0,
        n: n as u32,
        k: k as u32,
    };
    if format == Format::Nvfp4 {
        let amax_name = format!("{prefix}{name}_weight_amax");
        let den_name = format!("{prefix}{name}_weight_outer_scale_denominator");
        let bytes = ck.expect(&amax_name, DType::F32, &[count])?;
        p.amax = loader.put(bytes)?;
        let bytes = ck.expect(&den_name, DType::F32, &[1])?;
        p.denominator = loader.put(bytes)?;
    }
    Ok(p)
}

/// Upload the checkpoint's two stored projections (`w13`, `w2`) without a
/// repack or an activation-quantization side input.
///
/// Upstream: `modelopt.zig:232  pub fn load`.
///
/// # Errors
/// [`Error::BadExperts`] for a count or width the kernel does not take, or
/// the projection's own refusal.
pub fn load<B: Buffer>(
    loader: &mut Loader<'_, B>,
    ck: &mut Checkpoint,
    prefix: &str,
    format: Format,
    count: usize,
    hidden: usize,
    intermediate: usize,
) -> Result<Layer, Error> {
    if count == 0 || count > MAX_EXPERTS || hidden % 32 != 0 || intermediate % 32 != 0 {
        return Err(Error::BadExperts);
    }
    Ok(Layer {
        format,
        experts: count as u32,
        w13: load_projection(
            loader,
            ck,
            prefix,
            "w13",
            format,
            count,
            2 * intermediate,
            hidden,
        )?,
        w2: load_projection(
            loader,
            ck,
            prefix,
            "w2",
            format,
            count,
            hidden,
            intermediate,
        )?,
    })
}
