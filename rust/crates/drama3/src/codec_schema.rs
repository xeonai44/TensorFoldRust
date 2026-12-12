//! The fixed FP32 codec geometry consumed by both backends, checked before
//! upload.
//!
//! Port of `zig/src/families/drama3/codec_schema.zig` (95 lines).

/// The schema's refusal (upstream's `error.BadTensor`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadTensor;

impl std::fmt::Display for BadTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadTensor")
    }
}

impl std::error::Error for BadTensor {}

fn eq(a: &str, b: &str) -> bool {
    a == b
}

/// The element count of a codec tensor name.
///
/// Upstream: `codec_schema.zig:7  pub fn count`.
///
/// # Errors
/// [`BadTensor`] for a name the schema does not know.
pub fn count(name: &str) -> Result<usize, BadTensor> {
    let parts: Vec<&str> = name.split('.').collect();
    if parts.len() > 8 || parts.len() < 2 {
        return Err(BadTensor);
    }
    let p = &parts[..];
    let n = p.len();
    if eq(p[0], "vq") && n == 2 {
        if eq(p[1], "table") {
            return Ok(13312 * 1024);
        }
        if eq(p[1], "cbn") {
            return Ok(13312 * 8);
        }
        if eq(p[1], "in_w") {
            return Ok(10 * 8 * 1024);
        }
        if eq(p[1], "in_b") {
            return Ok(10 * 8);
        }
    }
    if eq(p[0], "post") || eq(p[0], "pre") {
        return tf(&p[1..], 8);
    }
    if eq(p[0], "up") || eq(p[0], "down") {
        let i: usize = p[1].parse().map_err(|_| BadTensor)?;
        if i >= 2 {
            return Err(BadTensor);
        }
        if n == 3 {
            if eq(p[2], "b") {
                return Ok(if eq(p[0], "up") { 2048 } else { 1024 });
            }
            if eq(p[2], "wa") || eq(p[2], "w") {
                return Ok(2 * 1024 * 1024);
            }
        }
        if n == 4 && eq(p[2], "cn") {
            let f = p[3];
            if eq(f, "dw") {
                return Ok(1024 * 7);
            }
            if eq(f, "pw1") || eq(f, "pw2") {
                return Ok(4096 * 1024);
            }
            if eq(f, "pw1_b") {
                return Ok(4096);
            }
            for s in ["dw_b", "ln_w", "ln_b", "pw2_b", "gamma"] {
                if eq(f, s) {
                    return Ok(1024);
                }
            }
        }
    }
    let dec = eq(p[0], "dec");
    if !dec && !eq(p[0], "enc") {
        return Err(BadTensor);
    }
    if n == 2 {
        let f = p[1];
        if eq(f, "conv0") {
            return Ok(if dec { 7 * 1536 * 1024 } else { 7 * 64 });
        }
        if eq(f, "conv0_b") {
            return Ok(if dec { 1536 } else { 64 });
        }
        if eq(f, "final") {
            return Ok(if dec { 7 * 96 } else { 3 * 1024 * 1024 });
        }
        if eq(f, "final_b") {
            return Ok(if dec { 1 } else { 1024 });
        }
        if eq(f, "final_alpha") {
            return Ok(if dec { 96 } else { 1024 });
        }
    }
    let bi: usize = p[1].parse().map_err(|_| BadTensor)?;
    if bi >= 4 || n < 3 {
        return Err(BadTensor);
    }
    if eq(p[2], "tf") && !dec && bi == 3 {
        return tf(&p[3..], 4);
    }
    let cin: usize = if dec { 1536 >> bi } else { 64 << bi };
    let cout = if dec { cin / 2 } else { cin * 2 };
    if n == 3 {
        if eq(p[2], "alpha") {
            return Ok(cin);
        }
        let strides: [usize; 4] = if dec { [8, 8, 4, 2] } else { [2, 4, 8, 8] };
        if eq(p[2], "b") {
            return Ok(if dec { strides[bi] * cout } else { cout });
        }
        if eq(p[2], "wa") || eq(p[2], "wb") {
            return Ok(strides[bi] * cin * cout);
        }
    }
    if n == 4 && p[2].starts_with("ru") {
        let ri: usize = p[2][2..].parse().map_err(|_| BadTensor)?;
        if ri >= 3 {
            return Err(BadTensor);
        }
        let d = if dec { cout } else { cin };
        if eq(p[3], "c7") {
            return Ok(7 * d * d);
        }
        if eq(p[3], "c1") {
            return Ok(d * d);
        }
        for f in ["a1", "a2", "c7_b", "c1_b"] {
            if eq(p[3], f) {
                return Ok(d);
            }
        }
    }
    Err(BadTensor)
}

/// The transformer stack's counts for `layers` layers.
fn tf(p: &[&str], layers: usize) -> Result<usize, BadTensor> {
    if p.len() == 1 && eq(p[0], "norm") {
        return Ok(1024);
    }
    if p.len() != 2 {
        return Err(BadTensor);
    }
    let i: usize = p[0].parse().map_err(|_| BadTensor)?;
    if i >= layers {
        return Err(BadTensor);
    }
    if eq(p[1], "wqkv") {
        return Ok(3 * 1024 * 1024);
    }
    if eq(p[1], "wo") {
        return Ok(1024 * 1024);
    }
    if eq(p[1], "w13") {
        return Ok(2 * 3072 * 1024);
    }
    if eq(p[1], "w2") {
        return Ok(3072 * 1024);
    }
    for f in ["attn_norm", "ffn_norm", "g_attn", "g_ffn"] {
        if eq(p[1], f) {
            return Ok(1024);
        }
    }
    Err(BadTensor)
}

/// Checks an upload's element count against the schema.
///
/// Upstream: `codec_schema.zig:85  pub fn validate`.
///
/// # Errors
/// [`BadTensor`] for an unknown name or a mismatched count.
pub fn validate(name: &str, elements: usize) -> Result<(), BadTensor> {
    if elements != count(name)? {
        return Err(BadTensor);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors codec_schema.zig:89: codec uploads reject undersized and
    /// unknown tensors before GPU access.
    #[test]
    fn the_uploads_are_checked() {
        validate("dec.0.wa", 8 * 768 * 1536).expect("a decoder weight");
        validate("enc.3.tf.0.w13", 2 * 3072 * 1024).expect("an encoder mlp");
        for (name, n) in [
            ("post.0.attn_norm", 1),
            ("up.2.wa", 1),
            ("enc.0.tf.0.w13", 1),
        ] {
            assert_eq!(validate(name, n), Err(BadTensor), "{name}");
        }
    }

    /// Upstream has no walk for the table itself; this one pins a few counts
    /// and the name bounds.
    #[test]
    fn the_table_counts() {
        assert_eq!(count("vq.table"), Ok(13312 * 1024));
        assert_eq!(count("vq.in_w"), Ok(10 * 8 * 1024));
        assert_eq!(count("post.0.wqkv"), Ok(3 * 1024 * 1024));
        assert_eq!(count("pre.norm"), Ok(1024));
        assert_eq!(count("dec.final"), Ok(7 * 96));
        assert_eq!(count("enc.final"), Ok(3 * 1024 * 1024));
        assert_eq!(count("dec.0.wa"), Ok(8 * 768 * 1536));
        assert_eq!(count("down.1.b"), Ok(1024));
        assert_eq!(count("up.0.b"), Ok(2048));
        for bad in [
            "",
            "dec",
            "a.b.c.d.e.f.g.h.i",
            "post.9.wqkv",
            "dec.5.wa",
            "x.0.wa",
        ] {
            assert_eq!(count(bad), Err(BadTensor), "{bad:?}");
        }
    }
}
