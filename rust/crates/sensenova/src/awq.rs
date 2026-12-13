//! AutoAWQ (4-bit, group_size 128, zero_point=true) unpacker and lossless
//! FP32 metadata repacker for M5 and M3.
//!
//! Port of `zig/src/families/sensenova_loop/awq.zig` (584 lines). Allocator
//! parameters become owning `Vec`s; the test generator uses the port's
//! SplitMix stand-in for `std.Random`.

use serde_json::Value as Json;
use tensorfold_core::tfq4_format::half_to_f32;

/// The quantization group.
///
/// Upstream: `awq.zig:4  pub const group_size`.
pub const GROUP_SIZE: usize = 128;
/// The code width.
///
/// Upstream: `awq.zig:5  pub const bits`.
pub const BITS: u8 = 4;

/// AutoAWQ packs logical columns `[0,2,4,6,1,3,5,7]` into nibbles 0..7;
/// column c sits at nibble `AWQ_NIBBLE_ORDER[c]`.
///
/// Upstream: `awq.zig:8  pub const awq_nibble_order`.
pub const AWQ_NIBBLE_ORDER: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];
/// The shift of each column's nibble.
///
/// Upstream: `awq.zig:9  pub const awq_shifts`.
pub const AWQ_SHIFTS: [u32; 8] = [0, 16, 4, 20, 8, 24, 12, 28];

/// Lossless group metadata: f32 scale and bias = -z * scale (0-ULP exact for
/// F16/BF16 scales and 4-bit zero).
///
/// Upstream: `awq.zig:12  pub const Float2`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Float2 {
    pub scale: f32,
    pub bias: f32,
}

/// The stored scale type.
///
/// Upstream: `awq.zig:17  pub const ScaleDType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleDType {
    F16,
    Bf16,
    F32,
}

impl ScaleDType {
    /// The bytes one scale takes.
    ///
    /// Upstream: `awq.zig:22  pub fn byteSize`.
    pub fn byte_size(self) -> usize {
        match self {
            ScaleDType::F16 | ScaleDType::Bf16 => 2,
            ScaleDType::F32 => 4,
        }
    }

    /// The enum's backing integer, for test seeds.
    #[cfg(test)]
    fn backing(self) -> u64 {
        match self {
            ScaleDType::F16 => 0,
            ScaleDType::Bf16 => 1,
            ScaleDType::F32 => 2,
        }
    }
}

/// The packed layout.
///
/// Upstream: `awq.zig:30  pub const Layout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    M5Tile,
    M3Row,
}

/// Parsed `quantization_config` / `quantization` for AutoAWQ GEMM.
///
/// Upstream: `awq.zig:33  pub const Config`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Config {
    pub bits: u8,
    pub group_size: usize,
    pub zero_point: bool,
    pub modules_to_not_convert: Vec<String>,
}

impl Config {
    /// Whether a tensor key is quantized: not under a skipped module's name,
    /// as a prefix, suffix or dotted part.
    ///
    /// Upstream: `awq.zig:45  pub fn isQuantized`.
    pub fn is_quantized(&self, key: &str) -> bool {
        for skip in &self.modules_to_not_convert {
            if key == skip {
                return false;
            }
            if key.starts_with(skip.as_str())
                && key.len() > skip.len()
                && key.as_bytes()[skip.len()] == b'.'
            {
                return false;
            }
            if key.ends_with(skip.as_str())
                && key.len() > skip.len()
                && key.as_bytes()[key.len() - skip.len() - 1] == b'.'
            {
                return false;
            }
            if skip.len() + 2 <= 256 && key.contains(&format!(".{skip}.")) {
                return false;
            }
        }
        true
    }
}

/// Why an AWQ tensor or config refused.
///
/// Upstream: the error sets of `awq.zig`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedQuantization,
    LossyAwqScaleBias,
    InvalidAwqShape,
    InvalidAwqStorage,
    EmptyAwqParts,
    MismatchedAwqK,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedQuantization => "UnsupportedQuantization",
            Error::LossyAwqScaleBias => "LossyAwqScaleBias",
            Error::InvalidAwqShape => "InvalidAwqShape",
            Error::InvalidAwqStorage => "InvalidAwqStorage",
            Error::EmptyAwqParts => "EmptyAwqParts",
            Error::MismatchedAwqK => "MismatchedAwqK",
        })
    }
}

impl std::error::Error for Error {}

/// The quant object of a config root: `quantization_config` or
/// `quantization`, at the root or under `text_config`.
///
/// Upstream: `awq.zig:63  fn findQuantObject`.
fn find_quant_object(
    root: &serde_json::Map<String, Json>,
) -> Option<&serde_json::Map<String, Json>> {
    for k in ["quantization_config", "quantization"] {
        if let Some(v) = root.get(k) {
            if let Some(obj) = v.as_object() {
                return Some(obj);
            }
        }
    }
    if let Some(tc) = root.get("text_config") {
        if let Some(tc) = tc.as_object() {
            for k in ["quantization_config", "quantization"] {
                if let Some(v) = tc.get(k) {
                    if let Some(obj) = v.as_object() {
                        return Some(obj);
                    }
                }
            }
        }
    }
    None
}

/// The AWQ config a parsed `config.json` names, or None when it names another
/// quantization.
///
/// Upstream: `awq.zig:75  pub fn parseConfig`.
///
/// # Errors
/// A quantization shape AutoAWQ GEMM does not serve.
pub fn parse_config(root: &Json) -> Result<Option<Config>, Error> {
    let root = root.as_object().ok_or(Error::UnsupportedQuantization)?;
    let Some(obj) = find_quant_object(root) else {
        return Ok(None);
    };
    let Some(qm) = obj.get("quant_method") else {
        return Ok(None);
    };
    let Some(qm) = qm.as_str() else {
        return Err(Error::UnsupportedQuantization);
    };
    if !qm.eq_ignore_ascii_case("awq") {
        return Ok(None);
    }

    if let Some(ver) = obj.get("version") {
        match ver.as_str() {
            Some(v) if v.eq_ignore_ascii_case("gemm") => {}
            _ => return Err(Error::UnsupportedQuantization),
        }
    }
    let b_val = obj.get("bits").or_else(|| obj.get("w_bit"));
    let b_int: i64 = match b_val {
        Some(v) => v.as_i64().ok_or(Error::UnsupportedQuantization)?,
        None => 4,
    };
    if b_int != 4 {
        return Err(Error::UnsupportedQuantization);
    }

    let g_val = obj.get("group_size").or_else(|| obj.get("q_group_size"));
    let g_int: i64 = match g_val {
        Some(v) => v.as_i64().ok_or(Error::UnsupportedQuantization)?,
        None => 128,
    };
    if g_int != 128 {
        return Err(Error::UnsupportedQuantization);
    }

    let zp = match obj.get("zero_point") {
        Some(v) => v.as_bool().ok_or(Error::UnsupportedQuantization)?,
        None => true,
    };
    if !zp {
        return Err(Error::UnsupportedQuantization);
    }

    let mut skips: Vec<String> = Vec::new();
    if let Some(m) = obj.get("modules_to_not_convert") {
        let Some(items) = m.as_array() else {
            return Err(Error::UnsupportedQuantization);
        };
        for item in items {
            let Some(text) = item.as_str() else {
                return Err(Error::UnsupportedQuantization);
            };
            skips.push(text.to_string());
        }
    }
    Ok(Some(Config {
        bits: 4,
        group_size: 128,
        zero_point: true,
        modules_to_not_convert: skips,
    }))
}

/// The low nibble of a column in a packed word.
///
/// Upstream: `awq.zig:110  pub inline fn unpackNibble`.
pub fn unpack_nibble(word: u32, col_mod_8: usize) -> u8 {
    ((word >> AWQ_SHIFTS[col_mod_8]) & 0xF) as u8
}

/// The packed word of eight columns.
///
/// Upstream: `awq.zig:114  pub inline fn packAwqWord`.
pub fn pack_awq_word(cols: [u8; 8]) -> u32 {
    let order: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
    let mut w: u32 = 0;
    for (i, c) in order.into_iter().enumerate() {
        w |= u32::from(cols[c]) << (4 * i);
    }
    w
}

/// One scale from the stored bytes.
///
/// Upstream: `awq.zig:121  pub inline fn loadScale`.
pub fn load_scale(dtype: ScaleDType, bytes: &[u8], idx: usize) -> f32 {
    match dtype {
        ScaleDType::F16 => half_to_f32(u16::from_le_bytes(
            bytes[2 * idx..][..2].try_into().expect("two bytes"),
        )),
        ScaleDType::Bf16 => {
            let bits = u16::from_le_bytes(bytes[2 * idx..][..2].try_into().expect("two bytes"));
            f32::from_bits(u32::from(bits) << 16)
        }
        ScaleDType::F32 => f32::from_bits(u32::from_le_bytes(
            bytes[4 * idx..][..4].try_into().expect("four bytes"),
        )),
    }
}

/// The exact scale/bias pair for a zero point.
///
/// Upstream: `awq.zig:129  pub inline fn losslessMeta`.
///
/// # Errors
/// A non-finite scale, or a bias the f32 metadata cannot hold exactly.
pub fn lossless_meta(scale: f32, zero: u8) -> Result<Float2, Error> {
    if !scale.is_finite() {
        return Err(Error::LossyAwqScaleBias);
    }
    if zero == 0 {
        return Ok(Float2 { scale, bias: 0.0 });
    }
    let exact: f64 = -f64::from(zero) * f64::from(scale);
    let bias: f32 = exact as f32;
    if !bias.is_finite() || f64::from(bias) != exact {
        return Err(Error::LossyAwqScaleBias);
    }
    Ok(Float2 { scale, bias })
}

/// Raw AutoAWQ tensors for a single projection `[N, K]`: `qweight [K, N/8]`,
/// `qzeros [K/128, N/8]`, `scales [K/128, N]`.
///
/// Upstream: `awq.zig:143  pub const Part`.
#[derive(Clone, Copy, Debug)]
pub struct Part<'a> {
    pub n: usize,
    pub k: usize,
    pub qweight: &'a [u32],
    pub qzeros: &'a [u32],
    pub scales: &'a [u8],
    pub scales_dtype: ScaleDType,
    pub input_scale: Option<&'a [f32]>,
}

/// Checks a part's shapes and storage lengths.
///
/// Upstream: `awq.zig:153  pub fn validatePart`.
///
/// # Errors
/// A bad shape or a storage length that disagrees with it.
pub fn validate_part(p: &Part<'_>) -> Result<(), Error> {
    if p.n == 0 || p.n % 8 != 0 || p.k == 0 || p.k % GROUP_SIZE != 0 {
        return Err(Error::InvalidAwqShape);
    }
    let kg = p.k / GROUP_SIZE;
    if p.qweight.len() != p.k * (p.n / 8) {
        return Err(Error::InvalidAwqStorage);
    }
    if p.qzeros.len() != kg * (p.n / 8) {
        return Err(Error::InvalidAwqStorage);
    }
    if p.scales.len() != kg * p.n * p.scales_dtype.byte_size() {
        return Err(Error::InvalidAwqStorage);
    }
    if let Some(is) = p.input_scale {
        if is.len() != p.k {
            return Err(Error::InvalidAwqStorage);
        }
    }
    Ok(())
}

/// Whether two optional input scales are byte-identical.
fn input_scale_eql(a: Option<&[f32]>, b: Option<&[f32]>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()) && a.len() == b.len()
        }
        _ => false,
    }
}

/// True when parts share the same K and identical optional `input_scale`
/// (can stack along N into one projection).
///
/// Upstream: `awq.zig:170  pub fn canStack`.
///
/// # Errors
/// No parts, an invalid part, or a different K.
pub fn can_stack(parts: &[Part<'_>]) -> Result<bool, Error> {
    if parts.is_empty() {
        return Err(Error::EmptyAwqParts);
    }
    for p in parts {
        validate_part(p)?;
    }
    let k0 = parts[0].k;
    let is0 = parts[0].input_scale;
    for p in &parts[1..] {
        if p.k != k0 {
            return Err(Error::MismatchedAwqK);
        }
        if !input_scale_eql(is0, p.input_scale) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The packed weight words of a total N and K in a layout.
///
/// Upstream: `awq.zig:182  pub fn weightWords`.
pub fn weight_words(n_total: usize, k: usize, layout: Layout) -> usize {
    match layout {
        Layout::M5Tile => n_total.div_ceil(32) * (k / GROUP_SIZE) * 32 * 16,
        Layout::M3Row => n_total * (k / 8),
    }
}

/// The metadata entries of a total N and K.
///
/// Upstream: `awq.zig:189  pub fn metaCount`.
pub fn meta_count(n_total: usize, k: usize) -> usize {
    n_total * (k / GROUP_SIZE)
}

/// Repacks one or more AutoAWQ parts (stacked along N) into M5 tile
/// `[tile_n][KG][32][16]` or M3 row `[N][K/8]` layout.
///
/// Upstream: `awq.zig:194  pub fn packParts`.
///
/// # Errors
/// No parts, an invalid part, a different K, or output lengths that
/// disagree, or a lossy scale/bias.
pub fn pack_parts(
    parts: &[Part<'_>],
    layout: Layout,
    out_w: &mut [u32],
    out_sb: &mut [Float2],
) -> Result<(), Error> {
    if parts.is_empty() {
        return Err(Error::EmptyAwqParts);
    }
    let k = parts[0].k;
    let mut n_total: usize = 0;
    for p in parts {
        validate_part(p)?;
        if p.k != k {
            return Err(Error::MismatchedAwqK);
        }
        n_total += p.n;
    }
    if out_w.len() != weight_words(n_total, k, layout) || out_sb.len() != meta_count(n_total, k) {
        return Err(Error::InvalidAwqStorage);
    }
    out_w.fill(0);
    let kg = k / GROUP_SIZE;
    let kw_row = k / 8;

    let mut n_base: usize = 0;
    for p in parts {
        let pn8 = p.n / 8;
        for g in 0..kg {
            for nl in 0..p.n {
                let ng = n_base + nl;
                let sc = load_scale(p.scales_dtype, p.scales, g * p.n + nl);
                let zp = unpack_nibble(p.qzeros[g * pn8 + nl / 8], nl % 8);
                let sb = lossless_meta(sc, zp)?;
                match layout {
                    Layout::M5Tile => out_sb[g * n_total + ng] = sb,
                    Layout::M3Row => out_sb[ng * kg + g] = sb,
                }
            }
            for c8 in 0..pn8 {
                for w16 in 0..16 {
                    let k0 = g * GROUP_SIZE + w16 * 8;
                    let mut row_words = [0u32; 8];
                    for (j, word) in row_words.iter_mut().enumerate() {
                        *word = p.qweight[(k0 + j) * pn8 + c8];
                    }
                    for c in 0..8 {
                        let mut packed_k: u32 = 0;
                        for (j, &word) in row_words.iter().enumerate() {
                            packed_k |= u32::from(unpack_nibble(word, c)) << (4 * j);
                        }
                        let ng = n_base + c8 * 8 + c;
                        match layout {
                            Layout::M5Tile => {
                                let tile = ng / 32;
                                let col = ng % 32;
                                out_w[((tile * kg + g) * 32 + col) * 16 + w16] = packed_k;
                            }
                            Layout::M3Row => out_w[ng * kw_row + g * 16 + w16] = packed_k,
                        }
                    }
                }
            }
        }
        n_base += p.n;
    }
    Ok(())
}

/// One packed projection.
///
/// Upstream: `awq.zig:251  pub const PackedBundle`.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedBundle {
    pub n: usize,
    pub k: usize,
    pub layout: Layout,
    pub w: Vec<u32>,
    pub sb: Vec<Float2>,
    pub input_scale: Option<Vec<f32>>,
}

/// Packs parts into one stacked bundle when `input_scale` matches across all
/// parts, else per-part bundles.
///
/// Upstream: `awq.zig:268  pub fn packBundles`.
///
/// # Errors
/// The parts refuse (see [`can_stack`]) or a scale/bias is lossy.
pub fn pack_bundles(parts: &[Part<'_>], layout: Layout) -> Result<Vec<PackedBundle>, Error> {
    if can_stack(parts)? {
        let k = parts[0].k;
        let n_total: usize = parts.iter().map(|p| p.n).sum();
        let mut w = vec![0u32; weight_words(n_total, k, layout)];
        let mut sb = vec![Float2::default(); meta_count(n_total, k)];
        pack_parts(parts, layout, &mut w, &mut sb)?;
        let input_scale = parts[0].input_scale.map(<[f32]>::to_vec);
        return Ok(vec![PackedBundle {
            n: n_total,
            k,
            layout,
            w,
            sb,
            input_scale,
        }]);
    }
    let mut out = Vec::with_capacity(parts.len());
    for p in parts {
        let mut w = vec![0u32; weight_words(p.n, p.k, layout)];
        let mut sb = vec![Float2::default(); meta_count(p.n, p.k)];
        pack_parts(std::slice::from_ref(p), layout, &mut w, &mut sb)?;
        out.push(PackedBundle {
            n: p.n,
            k: p.k,
            layout,
            w,
            sb,
            input_scale: p.input_scale.map(<[f32]>::to_vec),
        });
    }
    Ok(out)
}

/// Float64 reference dequantization `[N_total, K]` directly from raw AutoAWQ
/// tensors.
///
/// Upstream: `awq.zig:305  pub fn dequantWeightsF64`.
///
/// # Errors
/// No parts, an invalid part, a different K, or an output length that
/// disagrees.
pub fn dequant_weights_f64(parts: &[Part<'_>], out: &mut [f64]) -> Result<(), Error> {
    if parts.is_empty() {
        return Err(Error::EmptyAwqParts);
    }
    let k = parts[0].k;
    let mut n_total: usize = 0;
    for p in parts {
        validate_part(p)?;
        if p.k != k {
            return Err(Error::MismatchedAwqK);
        }
        n_total += p.n;
    }
    if out.len() != n_total * k {
        return Err(Error::InvalidAwqStorage);
    }
    let mut n_base: usize = 0;
    for p in parts {
        let pn8 = p.n / 8;
        for nl in 0..p.n {
            let ng = n_base + nl;
            for ki in 0..k {
                let g = ki / GROUP_SIZE;
                let q = unpack_nibble(p.qweight[ki * pn8 + nl / 8], nl % 8);
                let z = unpack_nibble(p.qzeros[g * pn8 + nl / 8], nl % 8);
                let sc = load_scale(p.scales_dtype, p.scales, g * p.n + nl);
                out[ng * k + ki] = (f64::from(q) - f64::from(z)) * f64::from(sc);
            }
        }
        n_base += p.n;
    }
    Ok(())
}

/// Float64 dequantization `[N, K]` from repacked M5 or M3 layout via stored
/// f32 scale and bias.
///
/// Upstream: `awq.zig:333  pub fn dequantPackedF64`.
pub fn dequant_packed_f64(
    n: usize,
    k: usize,
    layout: Layout,
    w: &[u32],
    sb: &[Float2],
    out: &mut [f64],
) {
    let kg = k / GROUP_SIZE;
    let kw_row = k / 8;
    for ni in 0..n {
        for ki in 0..k {
            let g = ki / GROUP_SIZE;
            let w16 = (ki % GROUP_SIZE) / 8;
            let nib = 4 * (ki % 8);
            let word = match layout {
                Layout::M5Tile => w[((ni / 32 * kg + g) * 32 + (ni % 32)) * 16 + w16],
                Layout::M3Row => w[ni * kw_row + g * 16 + w16],
            };
            let q = (word >> nib) & 0xF;
            let meta = match layout {
                Layout::M5Tile => sb[g * n + ni],
                Layout::M3Row => sb[ni * kg + g],
            };
            out[ni * k + ki] = f64::from(q) * f64::from(meta.scale) + f64::from(meta.bias);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::test_rng::Rng;

    /// The synthetic tensors and the reference dequantization they imply.
    struct Syn {
        n: usize,
        k: usize,
        dtype: ScaleDType,
        qw: Vec<u32>,
        qz: Vec<u32>,
        sc: Vec<u8>,
        reference: Vec<f64>,
        input_scale: Option<Vec<f32>>,
    }

    impl Syn {
        fn part(&self) -> Part<'_> {
            Part {
                n: self.n,
                k: self.k,
                qweight: &self.qw,
                qzeros: &self.qz,
                scales: &self.sc,
                scales_dtype: self.dtype,
                input_scale: self.input_scale.as_deref(),
            }
        }
    }

    /// The f16 bit pattern of an f32, rounded to nearest even.
    fn half_bits(value: f32) -> u16 {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let man = bits & 0x7f_ffff;
        if exp == 0xff {
            return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
        }
        let e = exp - 127 + 15;
        if e >= 0x1f {
            return sign | 0x7c00;
        }
        if e <= 0 {
            if e < -10 {
                return sign;
            }
            let m = (man | 0x80_0000) >> (1 - e);
            let mut half = (m >> 13) as u16;
            let rem = m & 0x1fff;
            if rem > 0x1000 || (rem == 0x1000 && half & 1 == 1) {
                half += 1;
            }
            return sign | half;
        }
        let mut half = ((man >> 13) as u16) | ((e as u16) << 10);
        let rem = man & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && half & 1 == 1) {
            half += 1;
        }
        sign | half
    }

    /// Random AutoAWQ tensors and their reference dequantization.
    fn fill_synthetic_awq(
        n: usize,
        k: usize,
        dtype: ScaleDType,
        seed: u64,
        input_scale: Option<&[f32]>,
    ) -> Syn {
        let mut rng = Rng::new(seed);
        let kg = k / GROUP_SIZE;
        let n8 = n / 8;
        let mut qw = vec![0u32; k * n8];
        let mut qz = vec![0u32; kg * n8];
        let mut sc = vec![0u8; kg * n * dtype.byte_size()];
        let mut reference = vec![0f64; n * k];
        let mut q_plain = vec![0u8; k * n];
        let mut z_plain = vec![0u8; kg * n];

        for g in 0..kg {
            for ni in 0..n {
                z_plain[g * n + ni] = rng.less_than(16) as u8;
                let sign: f32 = if rng.less_than(2) == 1 { 1.0 } else { -1.0 };
                let raw_s: f32 = (rng.float32() * 0.05 + 0.002) * sign;
                match dtype {
                    ScaleDType::F16 => {
                        sc[2 * (g * n + ni)..][..2].copy_from_slice(&half_bits(raw_s).to_le_bytes())
                    }
                    ScaleDType::Bf16 => {
                        let u = raw_s.to_bits();
                        let b: u16 = ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16;
                        sc[2 * (g * n + ni)..][..2].copy_from_slice(&b.to_le_bytes());
                    }
                    ScaleDType::F32 => {
                        sc[4 * (g * n + ni)..][..4].copy_from_slice(&raw_s.to_bits().to_le_bytes())
                    }
                }
            }
            for c8 in 0..n8 {
                let mut cols = [0u8; 8];
                for (c, col) in cols.iter_mut().enumerate() {
                    *col = z_plain[g * n + c8 * 8 + c];
                }
                qz[g * n8 + c8] = pack_awq_word(cols);
            }
        }
        for ki in 0..k {
            for c8 in 0..n8 {
                let mut cols = [0u8; 8];
                for (c, col) in cols.iter_mut().enumerate() {
                    let q = rng.less_than(16) as u8;
                    q_plain[ki * n + c8 * 8 + c] = q;
                    *col = q;
                }
                qw[ki * n8 + c8] = pack_awq_word(cols);
            }
        }
        for ni in 0..n {
            for ki in 0..k {
                let g = ki / GROUP_SIZE;
                let sf = load_scale(dtype, &sc, g * n + ni);
                let q = q_plain[ki * n + ni];
                let z = z_plain[g * n + ni];
                reference[ni * k + ki] = (f64::from(q) - f64::from(z)) * f64::from(sf);
            }
        }
        Syn {
            n,
            k,
            dtype,
            qw,
            qz,
            sc,
            reference,
            input_scale: input_scale.map(<[f32]>::to_vec),
        }
    }

    /// Upstream: `awq.zig:436  test "test_awq: bit-exact unpack and repack for
    /// [0,2,4,6,1,3,5,7] with F16 and BF16 scales"`.
    #[test]
    fn bit_exact_unpack_and_repack() {
        let cols = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let word = pack_awq_word(cols);
        assert_eq!(word, 0x8642_7531);
        for (c, want) in cols.iter().enumerate() {
            assert_eq!(unpack_nibble(word, c), *want);
        }

        for dtype in [ScaleDType::F16, ScaleDType::Bf16] {
            for n in [40usize, 64] {
                let k: usize = 256;
                let syn =
                    fill_synthetic_awq(n, k, dtype, 0xA11CE + n as u64 + dtype.backing(), None);
                let mut ref_parts = vec![0f64; n * k];
                dequant_weights_f64(&[syn.part()], &mut ref_parts).expect("dequantized");
                assert_eq!(syn.reference, ref_parts);
                for layout in [Layout::M5Tile, Layout::M3Row] {
                    let mut w = vec![0u32; weight_words(n, k, layout)];
                    let mut sb = vec![Float2::default(); meta_count(n, k)];
                    pack_parts(&[syn.part()], layout, &mut w, &mut sb).expect("packed");
                    let mut got = vec![0f64; n * k];
                    dequant_packed_f64(n, k, layout, &w, &sb, &mut got);
                    // Every weight matches (q - z) * s within 0 ULP of the
                    // exact f32 metadata.
                    assert_eq!(got, syn.reference);
                }
            }
        }
    }

    /// Upstream: `awq.zig:475  test "test_awq: stacking matching input_scale
    /// vs per-part split when input_scale differs"`.
    #[test]
    fn stacking_matching_input_scale_splits_when_it_differs() {
        let k: usize = 128;
        let is_a: Vec<f32> = (0..k).map(|i| 1.0 + (i % 7) as f32 * 0.125).collect();
        let is_b: Vec<f32> = is_a.iter().map(|x| x + 0.5).collect();
        let p0 = fill_synthetic_awq(16, k, ScaleDType::F16, 101, Some(&is_a));
        let p1_match = fill_synthetic_awq(24, k, ScaleDType::F16, 202, Some(&is_a));
        let p1_diff = fill_synthetic_awq(24, k, ScaleDType::Bf16, 303, Some(&is_b));

        let stacked = pack_bundles(&[p0.part(), p1_match.part()], Layout::M5Tile).expect("packed");
        assert_eq!(stacked.len(), 1);
        assert_eq!(stacked[0].n, 40);
        let mut ref_stack = vec![0f64; 40 * k];
        dequant_weights_f64(&[p0.part(), p1_match.part()], &mut ref_stack).expect("dequantized");
        let mut got_stack = vec![0f64; 40 * k];
        dequant_packed_f64(
            40,
            k,
            Layout::M5Tile,
            &stacked[0].w,
            &stacked[0].sb,
            &mut got_stack,
        );
        assert_eq!(ref_stack, got_stack);

        let split = pack_bundles(&[p0.part(), p1_diff.part()], Layout::M3Row).expect("packed");
        assert_eq!(split.len(), 2);
        assert_eq!(split[0].n, 16);
        assert_eq!(split[1].n, 24);
    }

    /// Upstream: `awq.zig:510  test "test_awq: quantization_config parsing and
    /// modules_to_not_convert matching"`.
    #[test]
    fn config_parsing_and_modules_to_not_convert() {
        let text = r#"{"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": true, "version": "gemm", "modules_to_not_convert": ["lm_head", "visual"]}}"#;
        let parsed: Json = serde_json::from_str(text).expect("JSON");
        let cfg = parse_config(&parsed).expect("parsed").expect("a config");
        assert_eq!(cfg.bits, 4);
        assert_eq!(cfg.group_size, 128);
        assert!(!cfg.is_quantized("lm_head"));
        assert!(!cfg.is_quantized("model.visual.blocks.0.attn.qkv"));
        assert!(cfg.is_quantized("model.layers.0.self_attn.q_proj"));
        let legacy: Json =
            serde_json::from_str(r#"{"loop_awq_config":{"quant_method":"loop_awq"}}"#)
                .expect("JSON");
        assert!(parse_config(&legacy).expect("parsed").is_none());
    }

    /// Upstream: `awq.zig:530  test "test_awq: lossy F32 scales fail
    /// losslessMeta and packParts while exact scales reconstruct zero"`.
    #[test]
    fn lossy_scales_fail_and_exact_scales_reconstruct_zero() {
        let lossy_sc: f32 = f32::from_bits(0x3f800001);
        assert_eq!(lossless_meta(lossy_sc, 15), Err(Error::LossyAwqScaleBias));
        assert_eq!(lossless_meta(f32::NAN, 0), Err(Error::LossyAwqScaleBias));
        assert_eq!(
            lossless_meta(f32::INFINITY, 1),
            Err(Error::LossyAwqScaleBias)
        );
        assert_eq!(lossless_meta(lossy_sc, 0).expect("exact").bias, 0.0);
        assert_eq!(
            lossless_meta(lossy_sc, 8).expect("exact").bias,
            -8.0f32 * lossy_sc
        );

        let n: usize = 8;
        let k: usize = GROUP_SIZE;
        let qw = vec![0xffff_ffffu32; k * (n / 8)];
        let qz = [0xffff_ffffu32];
        let sc_lossy: Vec<u8> = (0..n).flat_map(|_| 0x3f800001u32.to_le_bytes()).collect();
        let sc_exact: Vec<u8> = (0..n)
            .flat_map(|_| 0.5f32.to_bits().to_le_bytes())
            .collect();
        let p_bad = Part {
            n,
            k,
            qweight: &qw,
            qzeros: &qz,
            scales: &sc_lossy,
            scales_dtype: ScaleDType::F32,
            input_scale: None,
        };
        let p_ok = Part {
            scales: &sc_exact,
            ..p_bad
        };
        let mut sb = vec![Float2::default(); meta_count(n, k)];
        for layout in [Layout::M5Tile, Layout::M3Row] {
            let mut w = vec![0u32; weight_words(n, k, layout)];
            assert_eq!(
                pack_parts(&[p_bad], layout, &mut w, &mut sb),
                Err(Error::LossyAwqScaleBias)
            );
            pack_parts(&[p_ok], layout, &mut w, &mut sb).expect("packed");
            let mut got = vec![0f64; n * k];
            dequant_packed_f64(n, k, layout, &w, &sb, &mut got);
            assert!(got.iter().all(|&v| v == 0.0));
        }
    }
}
