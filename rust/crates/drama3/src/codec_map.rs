//! The codec's tensors in native FP32 layouts, read from `codec.pth`; no
//! FP16 decoder image is reused.
//!
//! Port of `zig/src/families/drama3/codec_map.zig` (238 lines). Upstream's
//! arena allocator becomes owning `Vec`s; the PTH reader is
//! `tensorfold_core::torch_pth`.

use tensorfold_core::torch_pth as pth;

/// The mapper's refusals (codec_map.zig's `error.BadTensor` plus the
/// propagated PTH errors).
#[derive(Debug)]
pub enum Error {
    BadTensor,
    Pth(pth::Error),
}

impl PartialEq for Error {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Error::Pth(a), Error::Pth(b)) => a == b,
            (a, b) => std::mem::discriminant(a) == std::mem::discriminant(b),
        }
    }
}

impl Eq for Error {}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadTensor => f.write_str("BadTensor"),
            Error::Pth(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<pth::Error> for Error {
    fn from(e: pth::Error) -> Self {
        Error::Pth(e)
    }
}

enum Kind {
    Taps,
    Down,
    Up,
}

struct Weight {
    v: Vec<f32>,
    shape: Vec<u64>,
}

struct Reader<'a> {
    archive: &'a mut pth::Archive,
}

impl Reader<'_> {
    fn raw(&mut self, name: &str) -> Result<Vec<f32>, Error> {
        let shape = self.archive.tensor(name)?.shape.clone();
        let mut n: u64 = 1;
        for &d in &shape {
            n = n.checked_mul(d).ok_or(Error::BadTensor)?;
        }
        if n > 64 * 1024 * 1024 {
            return Err(Error::BadTensor);
        }
        Ok(self.archive.read_f32(name, &shape)?)
    }

    fn suff(&mut self, prefix: &str, suffix: &str) -> Result<Vec<f32>, Error> {
        self.raw(&format!("{prefix}.{suffix}"))
    }

    fn weight(&mut self, prefix: &str) -> Result<Weight, Error> {
        let plain = format!("{prefix}.weight");
        if self.archive.tensors.contains_key(plain.as_bytes()) {
            let shape = self.archive.tensor(&plain)?.shape.clone();
            return Ok(Weight {
                v: self.raw(&plain)?,
                shape,
            });
        }
        let modern = format!("{prefix}.parametrizations.weight.original1");
        let modern_g = format!("{prefix}.parametrizations.weight.original0");
        let (vn, gn) = if self.archive.tensors.contains_key(modern.as_bytes()) {
            (modern, modern_g)
        } else {
            (
                format!("{prefix}.weight_v"),
                format!("{prefix}.weight_g"),
            )
        };
        let shape = self.archive.tensor(&vn)?.shape.clone();
        let mut v = self.raw(&vn)?;
        let g = self.raw(&gn)?;
        fold(&mut v, &g)?;
        Ok(Weight { v, shape })
    }

    fn conv(
        &mut self,
        prefix: &str,
        kind: Kind,
        suffix: &str,
        stride: usize,
    ) -> Result<Vec<f32>, Error> {
        if suffix == "b" {
            let b = self.suff(prefix, "bias")?;
            if !matches!(kind, Kind::Up) {
                return Ok(b);
            }
            let mut out = vec![0f32; b.len() * stride];
            for j in 0..stride {
                out[j * b.len()..][..b.len()].copy_from_slice(&b);
            }
            return Ok(out);
        }
        let w = self.weight(prefix)?;
        if w.shape.len() != 3 {
            return Err(Error::BadTensor);
        }
        let x = w.shape[0] as usize;
        let y = w.shape[1] as usize;
        let k = w.shape[2] as usize;
        if matches!(kind, Kind::Taps) {
            let mut out = vec![0f32; w.v.len()];
            for j in 0..k {
                for o in 0..x {
                    for i in 0..y {
                        out[(j * x + o) * y + i] = w.v[(o * y + i) * k + j];
                    }
                }
            }
            return Ok(out);
        }
        if stride == 0 || (k != stride && k != 2 * stride) {
            return Err(Error::BadTensor);
        }
        let offset: usize = if suffix == "wb" { stride } else { 0 };
        if offset + stride > k {
            return Err(Error::BadTensor);
        }
        let mut out = vec![0f32; x * y * stride];
        if matches!(kind, Kind::Up) {
            for j in 0..stride {
                for o in 0..y {
                    for i in 0..x {
                        out[(j * y + o) * x + i] =
                            w.v[(i * y + o) * k + offset + j];
                    }
                }
            }
        } else {
            for o in 0..x {
                for j in 0..stride {
                    for i in 0..y {
                        out[(o * stride + j) * y + i] =
                            w.v[(o * y + i) * k + offset + j];
                    }
                }
            }
        }
        Ok(out)
    }

    fn tf(&mut self, prefix: &str, parts: &[&str]) -> Result<Vec<f32>, Error> {
        if parts.len() == 1 && parts[0] == "norm" {
            return self.suff(prefix, "norm.weight");
        }
        if parts.len() != 2 {
            return Err(Error::BadTensor);
        }
        let p = format!("{prefix}.layers.{}", parts[0]);
        let field = match parts[1] {
            "attn_norm" => "attention_norm.weight",
            "wqkv" => "attention.wqkv.weight",
            "wo" => "attention.wo.weight",
            "ffn_norm" => "ffn_norm.weight",
            "w2" => "feed_forward.w2.weight",
            "g_attn" => "attention_layer_scale.gamma",
            "g_ffn" => "ffn_layer_scale.gamma",
            "w13" => {
                let w1 = self.suff(&p, "feed_forward.w1.weight")?;
                let w3 = self.suff(&p, "feed_forward.w3.weight")?;
                let mut out = w1;
                out.extend_from_slice(&w3);
                return Ok(out);
            }
            _ => return Err(Error::BadTensor),
        };
        self.suff(&p, field)
    }

    fn cn(&mut self, p: &str, field: &str) -> Result<Vec<f32>, Error> {
        let suffix = match field {
            "dw" => "dwconv.conv.weight",
            "dw_b" => "dwconv.conv.bias",
            "ln_w" => "norm.weight",
            "ln_b" => "norm.bias",
            "pw1" => "pwconv1.weight",
            "pw1_b" => "pwconv1.bias",
            "pw2" => "pwconv2.weight",
            "pw2_b" => "pwconv2.bias",
            "gamma" => "gamma",
            _ => return Err(Error::BadTensor),
        };
        self.suff(p, suffix)
    }

    fn vq(&mut self, field: &str) -> Result<Vec<f32>, Error> {
        let width: usize = match field {
            "table" => 1024,
            "cbn" => 8,
            "in_w" => 8192,
            "in_b" => 8,
            _ => return Err(Error::BadTensor),
        };
        let books = field == "table" || field == "cbn";
        let mut out = vec![0f32; (if books { 13312 } else { 10 }) * width];
        let mut at: usize = 0;
        for i in 0..10 {
            let p = if i == 0 {
                "quantizer.semantic_quantizer.quantizers.0".to_string()
            } else {
                format!("quantizer.quantizer.quantizers.{}", i - 1)
            };
            if !books {
                let values = if field == "in_w" {
                    self.weight(&format!("{p}.in_proj"))?.v
                } else {
                    self.suff(&p, "in_proj.bias")?
                };
                if values.len() != width {
                    return Err(Error::BadTensor);
                }
                out[at..][..width].copy_from_slice(&values);
                at += width;
                continue;
            }
            let cb = self.suff(&p, "codebook.weight")?;
            let n: usize = if i == 0 { 4096 } else { 1024 };
            if cb.len() != n * 8 {
                return Err(Error::BadTensor);
            }
            if field == "cbn" {
                for j in 0..n {
                    let mut norm: f32 = 0.0;
                    for &v in &cb[j * 8..][..8] {
                        norm += v * v;
                    }
                    norm = norm.sqrt().max(1e-12);
                    for d in 0..8 {
                        out[at + j * 8 + d] = cb[j * 8 + d] / norm;
                    }
                }
            } else {
                let w = self.weight(&format!("{p}.out_proj"))?.v;
                let b = self.suff(&p, "out_proj.bias")?;
                if w.len() != 1024 * 8 || b.len() != 1024 {
                    return Err(Error::BadTensor);
                }
                for j in 0..n {
                    for o in 0..1024 {
                        let mut sum: f32 = 0.0;
                        for d in 0..8 {
                            sum = cb[j * 8 + d].mul_add(w[o * 8 + d], sum);
                        }
                        out[at + j * 1024 + o] = sum + b[o];
                    }
                }
            }
            at += n * width;
        }
        Ok(out)
    }

    fn mapped(&mut self, name: &str) -> Result<Vec<f32>, Error> {
        let parts: Vec<&str> = name.split('.').collect();
        if parts.len() > 8 || parts.len() < 2 {
            return Err(Error::BadTensor);
        }
        let p = &parts[..];
        let n = p.len();
        if p[0] == "vq" && n == 2 {
            return self.vq(p[1]);
        }
        if p[0] == "post" || p[0] == "pre" {
            let prefix = format!("quantizer.{}_module", p[0]);
            return self.tf(&prefix, &p[1..]);
        }
        if p[0] == "up" || p[0] == "down" {
            let base = if p[0] == "up" {
                format!("quantizer.upsample.{}", p[1])
            } else {
                format!("quantizer.downsample.{}", p[1])
            };
            if n == 4 && p[2] == "cn" {
                return self.cn(&format!("{base}.1"), p[3]);
            }
            if n != 3 {
                return Err(Error::BadTensor);
            }
            let kind = if p[0] == "up" { Kind::Up } else { Kind::Down };
            return self.conv(&format!("{base}.0.conv"), kind, p[2], 2);
        }
        let dec = p[0] == "dec";
        if !dec && p[0] != "enc" {
            return Err(Error::BadTensor);
        }
        let base = if dec { "decoder.model" } else { "encoder.block" };
        if n == 2 {
            if p[1] == "final_alpha" {
                return self.suff(&format!("{base}.5"), "alpha");
            }
            let final_ = p[1].starts_with("final");
            let prefix = format!("{base}.{}.conv", if final_ { 6 } else { 0 });
            return self.conv(
                &prefix,
                Kind::Taps,
                if p[1].ends_with("_b") { "b" } else { "taps" },
                1,
            );
        }
        let bi: usize = p[1].parse().map_err(|_| Error::BadTensor)?;
        if bi >= 4 {
            return Err(Error::BadTensor);
        }
        let bp = format!("{base}.{}.block", bi + 1);
        if p[2] == "tf" {
            return self.tf(&format!("{bp}.5"), &p[3..]);
        }
        if p[2].starts_with("ru") && n == 4 {
            let ri: usize = p[2][2..].parse().map_err(|_| Error::BadTensor)?;
            if ri >= 3 {
                return Err(Error::BadTensor);
            }
            let rp = format!("{bp}.{}.block", ri + if dec { 2 } else { 0 });
            if p[3] == "a1" || p[3] == "a2" {
                let index = if p[3] == "a1" { 0 } else { 2 };
                return self.suff(&format!("{rp}.{index}"), "alpha");
            }
            let index = if p[3].starts_with("c7") { 1 } else { 3 };
            return self.conv(
                &format!("{rp}.{index}.conv"),
                Kind::Taps,
                if p[3].ends_with("_b") { "b" } else { "taps" },
                1,
            );
        }
        if n != 3 {
            return Err(Error::BadTensor);
        }
        if p[2] == "alpha" {
            let index = if dec { 0 } else { 3 };
            return self.suff(&format!("{bp}.{index}"), "alpha");
        }
        let strides: [usize; 4] = if dec {
            [8, 8, 4, 2]
        } else {
            [2, 4, 8, 8]
        };
        self.conv(
            &format!("{bp}.{}.conv", if dec { 1 } else { 4 }),
            if dec { Kind::Up } else { Kind::Down },
            p[2],
            strides[bi],
        )
    }
}

/// Whether the archive holds the native PTH encoder pre-transformer tensor
/// mapped by `has` (codec_map.zig:194 `has`).
pub fn has(a: &pth::Archive, name: &str) -> bool {
    if !name.starts_with("enc.") || !name.ends_with(".tf.0.wqkv") {
        return false;
    }
    let Some(&byte) = name.as_bytes().get(4) else {
        return false;
    };
    if !byte.is_ascii_digit() {
        return false;
    }
    let bi = usize::from(byte - b'0');
    let raw = format!(
        "encoder.block.{}.block.5.layers.0.attention.wqkv.weight",
        bi + 1
    );
    a.tensors.contains_key(raw.as_bytes())
}

/// The mapped FP32 values of `name` from `codec.pth` (codec_map.zig:201
/// `read`).
///
/// # Errors
/// [`Error::BadTensor`] for an unknown tensor name or layout, or the
/// propagated PTH refusals.
pub fn read(a: &mut pth::Archive, name: &str) -> Result<Vec<f32>, Error> {
    let mut r = Reader { archive: a };
    r.mapped(name)
}

/// Upstream's gradient-norm fold: `v[i] *= gi / norm(row)` (codec_map.zig:221
/// `fold`).
///
/// # Errors
/// [`Error::BadTensor`] for an empty gradient or a degenerate row.
pub fn fold(v: &mut [f32], g: &[f32]) -> Result<(), Error> {
    if g.is_empty() || v.len() % g.len() != 0 {
        return Err(Error::BadTensor);
    }
    let row = v.len() / g.len();
    let mut width: usize = 1;
    while width < row.min(256) {
        width *= 2;
    }
    let mut partial = [0f32; 256];
    for (i, &gi) in g.iter().enumerate() {
        let r = &mut v[i * row..][..row];
        for (lane, slot) in partial.iter_mut().enumerate().take(width) {
            let mut sum: f32 = 0.0;
            let mut col = lane;
            while col < row {
                sum = r[col].mul_add(r[col], sum);
                col += 256;
            }
            *slot = sum;
        }
        let mut stride = width / 2;
        while stride != 0 {
            for lane in 0..stride {
                partial[lane] += partial[lane + stride];
            }
            stride /= 2;
        }
        let norm = partial[0].sqrt();
        if !norm.is_finite() || norm <= 0.0 {
            return Err(Error::BadTensor);
        }
        let inv = 1.0 / norm;
        for x in r.iter_mut() {
            *x = gi * *x * inv;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `codec_map.zig:232`: native fold keeps FP32 values and rejects
    /// degenerate rows.
    #[test]
    fn native_fold_keeps_fp32_values_and_rejects_degenerate_rows() {
        let mut v = [3f32, 4.0, 0.0, 5.0];
        fold(&mut v, &[10.0, 2.0]).unwrap();
        assert_eq!([6f32, 8.0, 0.0, 2.0], v);
        let mut zero = [0f32, 0.0];
        assert_eq!(Err(Error::BadTensor), fold(&mut zero, &[1.0]));
    }
}
