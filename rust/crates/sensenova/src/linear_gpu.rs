//! SenseNova-Loop host helpers for the BF16/AWQ W4A16 linear wrapper.
//!
//! Host-only subset of `zig/src/families/sensenova_loop/linear_gpu.zig`
//! (526 lines): launch-argument ABI records (`:76`-`:119`), row-tier and
//! split-K selection (`:128`-`:159`), pipeline-name selection from `pipeline`
//! (`:227`-`:262`) and `prepareBf16` (`:263`-`:267`). Device buffers, pipeline
//! cache, encoding and the Metal benchmark stay device-bound.

/// The shader entry-point name for a linear launch.
///
/// Upstream: `linear_gpu.zig:50  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Bf16Mv,
    Bf16Gemm,
    Bf16Splitk,
    Bf16SplitkSum,
    AwqM5Lane,
    AwqM5Mv,
    AwqM5Gemm,
    AwqM3Mv,
    AwqM3Qmm,
    AwqXsum,
    AwqScaleInput,
}

/// A pipeline-cache key (`linear_gpu.zig:64  pub const Key`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub kind: Kind,
    pub n: u32,
    pub k: u32,
    pub sk: u32,
    pub rows_tier: u32,
    pub prompt: bool,
    pub precompute_sums: bool,
    pub edge_m: bool,
    pub edge_n: bool,
}

impl Key {
    /// A key of `kind` with upstream's field defaults.
    #[must_use]
    pub fn of(kind: Kind) -> Key {
        Key {
            kind,
            n: 0,
            k: 0,
            sk: 1,
            rows_tier: 1,
            prompt: false,
            precompute_sums: false,
            edge_m: false,
            edge_n: false,
        }
    }
}

/// Host refusals of the linear wrapper (upstream's inferred error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidShape,
    InvalidMatrix,
    BufferTooSmall,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::InvalidShape => "InvalidShape",
            Error::InvalidMatrix => "InvalidMatrix",
            Error::BufferTooSmall => "BufferTooSmall",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// Split-output view (`linear_gpu.zig:12  pub const OutSplits`), minus the
/// device buffer references.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OutSplits {
    pub split1: u32,
    pub y1: bool,
    pub ldy1: u32,
    pub split2: u32,
    pub y2: bool,
    pub ldy2: u32,
}

/// `linear_gpu.zig:76  pub const Bf16Args`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bf16Args {
    pub rows: u32,
    pub n: u32,
    pub k: u32,
    pub ldy: u32,
    pub y1_addr: u64,
    pub y2_addr: u64,
    pub split1: u32,
    pub ldy1: u32,
    pub split2: u32,
    pub ldy2: u32,
}

/// `linear_gpu.zig:88  pub const AwqArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AwqArgs {
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub mp: i32,
    pub ldy: i32,
    pub split1: u32,
    pub y1_addr: u64,
    pub y2_addr: u64,
    pub ldy1: u32,
    pub split2: u32,
    pub ldy2: u32,
    pub pad: u32,
}

/// `linear_gpu.zig:102  pub const Bf16GemmArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bf16GemmArgs {
    pub p: [i32; 16],
    pub y1_addr: u64,
    pub y2_addr: u64,
    pub split1: u32,
    pub ldy1: u32,
    pub split2: u32,
    pub ldy2: u32,
}

/// `linear_gpu.zig:111  pub const Bf16SumArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bf16SumArgs {
    pub p: [i32; 6],
    pub y1_addr: u64,
    pub y2_addr: u64,
    pub split1: u32,
    pub ldy1: u32,
    pub split2: u32,
    pub ldy2: u32,
}

// Upstream: linear_gpu.zig:121 comptime ABI assertions.
const _: () = assert!(std::mem::size_of::<Bf16Args>() == 48);
const _: () = assert!(std::mem::offset_of!(Bf16Args, y1_addr) == 16);
const _: () = assert!(std::mem::size_of::<AwqArgs>() == 56);
const _: () = assert!(std::mem::offset_of!(AwqArgs, y1_addr) == 24);
const _: () = assert!(std::mem::size_of::<Bf16GemmArgs>() == 96);
const _: () = assert!(std::mem::offset_of!(Bf16GemmArgs, y1_addr) == 64);
const _: () = assert!(std::mem::size_of::<Bf16SumArgs>() == 56);
const _: () = assert!(std::mem::offset_of!(Bf16SumArgs, y1_addr) == 24);

/// Row tier for a decode take (`linear_gpu.zig:128  pub fn rowsTier`).
#[must_use]
pub fn rows_tier(rows: u32) -> u32 {
    if rows <= 1 {
        1
    } else if rows <= 2 {
        2
    } else if rows <= 4 {
        4
    } else if rows <= 8 {
        8
    } else if rows <= 16 {
        16
    } else {
        32
    }
}

/// Output columns one `bf16_mv` threadgroup covers (`linear_gpu.zig:137
/// pub fn bf16MvCols`).
#[must_use]
pub fn bf16_mv_cols(tier: u32) -> u32 {
    if tier == 1 {
        1
    } else if tier <= 4 {
        2
    } else {
        1
    }
}

/// Output columns one `awq_m3_mv` threadgroup covers (`linear_gpu.zig:141
/// pub fn awqM3MvCols`).
#[must_use]
pub fn awq_m3_mv_cols(tier: u32) -> u32 {
    if (2..=8).contains(&tier) { 2 } else { 1 }
}

/// Default split-K count (`linear_gpu.zig:145  pub fn decodeSk`).
#[must_use]
pub fn decode_sk(tensor_units: bool, is_awq: bool, n: u32, k: u32) -> u32 {
    if tensor_units && is_awq {
        if k >= 8192 {
            return 8;
        }
        if n <= 4096 {
            return 8;
        }
        if n == 12288 {
            return 2;
        }
        return 4;
    }
    if is_awq {
        if k >= 8192 {
            return 4;
        }
        if n >= 32768 {
            return 1;
        }
        return 2;
    }
    if n >= 32768 { 2 } else { 4 }
}

/// The shader function name `LinearGpu.pipeline` builds for `key`
/// (`linear_gpu.zig:227`-`:262`).
///
/// Labelled adaptation: Zig formats into a fixed 96-byte buffer and returns
/// `error.NoSpaceLeft` on overflow; Rust returns an owned `String`.
#[must_use]
pub fn pipeline_name(key: &Key) -> String {
    let bit = |b: bool| if b { 0 } else { 1 };
    match key.kind {
        Kind::Bf16Mv => format!("sn_bf16_mv_r{}_sk{}", key.rows_tier, key.sk),
        Kind::Bf16Gemm => format!("sn_bf16_gemm_{}{}", bit(key.edge_m), bit(key.edge_n)),
        Kind::Bf16Splitk => format!("sn_bf16_gemm_splitk_{}{}", bit(key.edge_m), bit(key.edge_n)),
        Kind::Bf16SplitkSum => "sn_bf16_gemm_splitk_sum".to_string(),
        Kind::AwqM5Lane => format!(
            "sn_awq_lane_sk{}_p{}_r{}",
            key.sk,
            u8::from(key.precompute_sums),
            u8::from(key.prompt)
        ),
        Kind::AwqM5Mv => format!("sn_awq_m5_mv_r{}_sk{}", key.rows_tier, key.sk),
        Kind::AwqM5Gemm => "sn_awq_gemm_m5".to_string(),
        Kind::AwqM3Mv => format!("sn_awq_row_mv_r{}_sk{}", key.rows_tier, key.sk),
        Kind::AwqM3Qmm => "sn_awq_qmm_m3".to_string(),
        Kind::AwqXsum => "sn_awq_xsum_128".to_string(),
        Kind::AwqScaleInput => "sn_awq_scale_input".to_string(),
    }
}

/// `prepareBf16`'s shape/alignment checks (`linear_gpu.zig:263`-`:267`) over
/// an explicit buffer length instead of a Metal buffer.
///
/// # Errors
/// `InvalidMatrix` for a zero extent, `k % 8 != 0` or misaligned offset;
/// `BufferTooSmall` when `off + n*k*2` does not fit `buffer_bytes`.
pub fn prepare_bf16(n: u32, k: u32, off: usize, buffer_bytes: usize) -> Result<(), Error> {
    if n == 0 || k == 0 || k % 8 != 0 || off % 16 != 0 {
        return Err(Error::InvalidMatrix);
    }
    let bytes = (n as usize)
        .checked_mul(k as usize)
        .and_then(|v| v.checked_mul(2))
        .ok_or(Error::BufferTooSmall)?;
    let end = off.checked_add(bytes).ok_or(Error::BufferTooSmall)?;
    if buffer_bytes < end {
        return Err(Error::BufferTooSmall);
    }
    Ok(())
}

/// `xsum128`'s shape checks (`linear_gpu.zig:277`).
///
/// # Errors
/// `InvalidShape` when rows or k is zero, `k % 128 != 0` or `stride < rows`.
pub fn check_xsum_shape(rows: u32, k: u32, stride: u32) -> Result<(), Error> {
    if rows == 0 || k == 0 || k % 128 != 0 || stride < rows {
        return Err(Error::InvalidShape);
    }
    Ok(())
}

/// `scaleInput`'s shape check (`linear_gpu.zig:288`).
///
/// # Errors
/// `InvalidShape` when rows or k is zero.
pub fn check_scale_input_shape(rows: u32, k: u32) -> Result<(), Error> {
    if rows == 0 || k == 0 {
        return Err(Error::InvalidShape);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: upstream has no inline test in `linear_gpu.zig`; this pins
    /// the comptime ABI asserts and the host selection/format rules.
    #[test]
    fn linear_gpu_host_launch_args_tiers_split_k_and_pipeline_names() {
        assert_eq!(std::mem::size_of::<Bf16Args>(), 48);
        assert_eq!(std::mem::offset_of!(Bf16Args, y1_addr), 16);
        assert_eq!(std::mem::size_of::<AwqArgs>(), 56);
        assert_eq!(std::mem::offset_of!(AwqArgs, y1_addr), 24);
        assert_eq!(std::mem::size_of::<Bf16GemmArgs>(), 96);
        assert_eq!(std::mem::offset_of!(Bf16GemmArgs, y1_addr), 64);
        assert_eq!(std::mem::size_of::<Bf16SumArgs>(), 56);
        assert_eq!(std::mem::offset_of!(Bf16SumArgs, y1_addr), 24);

        assert_eq!(rows_tier(0), 1);
        assert_eq!(rows_tier(1), 1);
        assert_eq!(rows_tier(2), 2);
        assert_eq!(rows_tier(3), 4);
        assert_eq!(rows_tier(4), 4);
        assert_eq!(rows_tier(8), 8);
        assert_eq!(rows_tier(9), 16);
        assert_eq!(rows_tier(16), 16);
        assert_eq!(rows_tier(17), 32);
        assert_eq!(rows_tier(512), 32);
        assert_eq!(bf16_mv_cols(1), 1);
        assert_eq!(bf16_mv_cols(2), 2);
        assert_eq!(bf16_mv_cols(4), 2);
        assert_eq!(bf16_mv_cols(8), 1);
        assert_eq!(awq_m3_mv_cols(1), 1);
        assert_eq!(awq_m3_mv_cols(2), 2);
        assert_eq!(awq_m3_mv_cols(8), 2);
        assert_eq!(awq_m3_mv_cols(16), 1);

        // tensor units + AWQ
        assert_eq!(decode_sk(true, true, 4096, 12288), 8);
        assert_eq!(decode_sk(true, true, 4096, 4096), 8);
        assert_eq!(decode_sk(true, true, 12288, 4096), 2);
        assert_eq!(decode_sk(true, true, 24576, 4096), 4);
        // AWQ without tensor units
        assert_eq!(decode_sk(false, true, 4096, 8192), 4);
        assert_eq!(decode_sk(false, true, 32768, 4096), 1);
        assert_eq!(decode_sk(false, true, 4096, 4096), 2);
        // BF16
        assert_eq!(decode_sk(false, false, 32768, 4096), 2);
        assert_eq!(decode_sk(true, false, 4096, 4096), 4);

        assert_eq!(pipeline_name(&Key::of(Kind::Bf16Mv)), "sn_bf16_mv_r1_sk1");
        let mut k = Key::of(Kind::Bf16Gemm);
        k.edge_m = true;
        assert_eq!(pipeline_name(&k), "sn_bf16_gemm_01");
        let mut k = Key::of(Kind::Bf16Splitk);
        k.sk = 4;
        assert_eq!(pipeline_name(&k), "sn_bf16_gemm_splitk_11");
        assert_eq!(
            pipeline_name(&Key::of(Kind::Bf16SplitkSum)),
            "sn_bf16_gemm_splitk_sum"
        );
        let mut k = Key::of(Kind::AwqM5Lane);
        k.sk = 8;
        k.precompute_sums = true;
        k.prompt = true;
        assert_eq!(pipeline_name(&k), "sn_awq_lane_sk8_p1_r1");
        let mut k = Key::of(Kind::AwqM5Mv);
        k.rows_tier = 4;
        k.sk = 2;
        assert_eq!(pipeline_name(&k), "sn_awq_m5_mv_r4_sk2");
        assert_eq!(pipeline_name(&Key::of(Kind::AwqM5Gemm)), "sn_awq_gemm_m5");
        let mut k = Key::of(Kind::AwqM3Mv);
        k.rows_tier = 16;
        k.sk = 8;
        assert_eq!(pipeline_name(&k), "sn_awq_row_mv_r16_sk8");
        assert_eq!(pipeline_name(&Key::of(Kind::AwqM3Qmm)), "sn_awq_qmm_m3");
        assert_eq!(pipeline_name(&Key::of(Kind::AwqXsum)), "sn_awq_xsum_128");
        assert_eq!(
            pipeline_name(&Key::of(Kind::AwqScaleInput)),
            "sn_awq_scale_input"
        );

        assert_eq!(prepare_bf16(1, 8, 0, 16), Ok(()));
        assert_eq!(prepare_bf16(1, 8, 16, 32), Ok(()));
        assert_eq!(prepare_bf16(0, 8, 0, 16), Err(Error::InvalidMatrix));
        assert_eq!(prepare_bf16(1, 0, 0, 16), Err(Error::InvalidMatrix));
        assert_eq!(prepare_bf16(1, 7, 0, 16), Err(Error::InvalidMatrix));
        assert_eq!(prepare_bf16(1, 8, 1, 32), Err(Error::InvalidMatrix));
        assert_eq!(prepare_bf16(1, 8, 0, 15), Err(Error::BufferTooSmall));
        assert_eq!(
            prepare_bf16(u32::MAX, u32::MAX - 7, 0, usize::MAX),
            Err(Error::BufferTooSmall)
        );
        assert_eq!(check_xsum_shape(1, 128, 1), Ok(()));
        assert_eq!(check_xsum_shape(1, 128, 0), Err(Error::InvalidShape));
        assert_eq!(check_xsum_shape(1, 64, 1), Err(Error::InvalidShape));
        assert_eq!(check_scale_input_shape(1, 1), Ok(()));
        assert_eq!(check_scale_input_shape(0, 1), Err(Error::InvalidShape));
        assert_eq!(Error::BufferTooSmall.name(), "BufferTooSmall");
    }
}
