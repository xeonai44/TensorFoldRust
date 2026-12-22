//! The tiny head of tools/clef_head_golden.py: counter-generated BF16 weights
//! and inputs, and a checkpoint writer.
//!
//! Port of `zig/src/core/joint_schema/tiny.zig` (132 lines). The golden
//! fixture (`fixtures/clef_tiny.json`) rides with the reference that reads it.

use crate::joint_schema::config::Config;
use crate::joint_schema::tensors;
use std::path::Path;

pub const CFG: Config = Config {
    hidden_size: 128,
    width: 32,
    routing_layers: 2,
    layers: 4,
    heads: 4,
    feedforward: 128,
};
pub const VOCAB: u32 = 40;
pub const ROWS: usize = 48;
pub const ZERO_TOKEN_ROW: usize = 29;

/// SplitMix64's output for state x.
///
/// Upstream: `tiny.zig:14  pub fn splitmix64`.
pub fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Upstream: `tiny.zig:21  pub fn fnv1a`.
pub fn fnv1a(name: &str) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for b in name.bytes() {
        h = (h ^ u32::from(b)).wrapping_mul(0x0100_0193);
    }
    h
}

/// A generated value's scale: `offset + k 2^-exp` with k in [-levels, levels].
///
/// Upstream: `tiny.zig:27  pub const Recipe`.
#[derive(Clone, Copy, Debug)]
pub struct Recipe {
    pub levels: u64,
    pub exp: i32,
    pub offset: f64,
}

/// `offset + k 2^-exp` with k in [-levels, levels]: the i-th value of the stream
/// `name`.
///
/// Upstream: `tiny.zig:30  pub fn grid`.
pub fn grid(name: &str, i: u64, r: Recipe) -> f64 {
    let k = (splitmix64((u64::from(fnv1a(name)) << 32) ^ i) % (2 * r.levels + 1)) as i64
        - r.levels as i64;
    r.offset + (k as f64) * 2f64.powi(-r.exp)
}

/// A head tensor's recipe from its name and shape alone, as the golden tool's
/// `recipe`.
///
/// Upstream: `tiny.zig:36  pub fn recipe`.
pub fn recipe(name: &str, shape: &[usize]) -> Recipe {
    let module_end = name.rfind('.').unwrap_or(name.len());
    let module_start = name[..module_end].rfind('.').map_or(0, |d| d + 1);
    if name[module_start..module_end].contains("norm") {
        return if name.ends_with(".weight") {
            Recipe { levels: 31, exp: 7, offset: 1.0 }
        } else {
            Recipe { levels: 31, exp: 8, offset: 0.0 }
        };
    }
    if name == "type_embedding.weight" {
        return Recipe { levels: 127, exp: 8, offset: 0.0 };
    }
    if name.ends_with("bias") {
        return Recipe { levels: 127, exp: 10, offset: 0.0 };
    }
    let last = *shape.last().expect("a non-scalar tensor has a dimension");
    let bit_length: i32 = (usize::BITS - last.leading_zeros()) as i32; // log2_int + 1
    Recipe { levels: 127, exp: (bit_length + 11).div_euclid(2), offset: 0.0 }
}

/// Upstream: `tiny.zig:47  pub const scalars`.
pub const SCALARS: [(&str, f64); 3] = [
    ("prior_logit_scale", 2.296_875),
    ("joint_logit_scale", 2.296_875),
    ("residual_gate", -2.0),
];

/// Element i of the head tensor `name`.
///
/// Upstream: `tiny.zig:50  pub fn value`.
pub fn value(name: &str, shape: &[usize], i: usize) -> f64 {
    for (n, v) in SCALARS {
        if n == name {
            return v;
        }
    }
    grid(name, i as u64, recipe(name, shape))
}

/// An exactly representable value's BF16 bits.
///
/// Upstream: `tiny.zig:56  pub fn bits`.
pub fn bits(v: f64) -> u16 {
    ((v as f32).to_bits() >> 16) as u16
}

/// The record's final-norm rows (rows x hidden), exact BF16 values.
///
/// Upstream: `tiny.zig:62  pub fn hidden`.
pub fn hidden() -> Vec<f64> {
    let mut out = vec![0.0; ROWS * CFG.hidden_size as usize];
    for (i, v) in out.iter_mut().enumerate() {
        *v = grid("hidden", i as u64, Recipe { levels: 127, exp: 4, offset: 0.0 });
    }
    out
}

/// The output-embedding table as BF16 bytes: row 0 zero, the rest generated.
///
/// Upstream: `tiny.zig:69  pub fn table`.
pub fn table() -> Vec<u8> {
    let h = CFG.hidden_size as usize;
    let mut out = vec![0u8; VOCAB as usize * h * 2];
    for i in 0..VOCAB as usize * h {
        let v = if i < h {
            0.0
        } else {
            grid("lm_head", (i - h) as u64, Recipe { levels: 127, exp: 7, offset: 0.0 })
        };
        out[2 * i..][..2].copy_from_slice(&bits(v).to_le_bytes());
    }
    out
}

/// Upstream: `tiny.zig:79  pub fn ids`.
pub fn ids() -> Vec<u32> {
    let mut out: Vec<u32> = (0..ROWS)
        .map(|i| {
            (1 + splitmix64((u64::from(fnv1a("ids")) << 32) ^ i as u64) % u64::from(VOCAB - 1))
                as u32
        })
        .collect();
    out[ZERO_TOKEN_ROW] = 0;
    out
}

/// How [`write`] departs from the generated head, for the loader's refusals.
///
/// Upstream: `tiny.zig:87  pub const Edit`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Edit<'a> {
    #[default]
    None,
    /// The tensor left out.
    Drop(&'a str),
    /// A tensor added under this name.
    Extra(&'a str),
    /// The tensor stored as F32.
    Dtype(&'a str),
    /// The tensor's last dimension one longer (a scalar becomes [2]).
    Shape(&'a str),
    /// The config file's text.
    Config(&'a str),
}

/// `joint_head_config.json` and `joint_head.safetensors` for the tiny head (or
/// `c`) in `dir`, with `edit` applied.
///
/// Upstream: `tiny.zig:97  pub fn write`.
///
/// # Errors
/// The file writes' refusal.
pub fn write(dir: &Path, c: Config, edit: Edit<'_>) -> std::io::Result<()> {
    let text = match edit {
        Edit::Config(text) => text.to_string(),
        _ => format!(
            "{{\"hidden_size\": {}, \"width\": {}, \"routing_layers\": {}, \"layers\": {}, \"heads\": {}, \"feedforward\": {}}}",
            c.hidden_size, c.width, c.routing_layers, c.layers, c.heads, c.feedforward
        ),
    };
    std::fs::write(dir.join("joint_head_config.json"), text)?;
    let mut listing = tensors::Listing::default();
    let _ = tensors::fill(c, &mut listing).expect("the listing takes every tensor");
    if let Edit::Extra(name) = edit {
        listing.names.push(name.to_string());
        listing.shapes.push(vec![2]);
    }
    let mut header = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
    let mut data: Vec<u8> = Vec::new();
    for (name, given) in listing.names.iter().zip(listing.shapes.iter()) {
        if let Edit::Drop(dropped) = edit
            && dropped == name
        {
            continue;
        }
        let f32s = matches!(edit, Edit::Dtype(d) if d == name);
        let mut shape = given.clone();
        if let Edit::Shape(edited) = edit
            && edited == name
        {
            if shape.is_empty() {
                shape = vec![2];
            } else {
                *shape.last_mut().expect("a dimension") += 1;
            }
        }
        let n: usize = shape.iter().product();
        let begin = data.len();
        for i in 0..n {
            let v = value(name, given, i);
            if f32s {
                data.extend_from_slice(&(v as f32).to_le_bytes());
            } else {
                data.extend_from_slice(&bits(v).to_le_bytes());
            }
        }
        header.push_str(&format!(
            ",\"{name}\":{{\"dtype\":\"{}\",\"shape\":[",
            if f32s { "F32" } else { "BF16" }
        ));
        for (i, d) in shape.iter().enumerate() {
            header.push_str(&format!("{}{d}", if i == 0 { "" } else { "," }));
        }
        header.push_str(&format!("],\"data_offsets\":[{begin},{}]}}", data.len()));
    }
    header.push('}');
    let mut image = Vec::with_capacity(8 + header.len() + data.len());
    image.extend_from_slice(&(header.len() as u64).to_le_bytes());
    image.extend_from_slice(header.as_bytes());
    image.extend_from_slice(&data);
    std::fs::write(dir.join("joint_head.safetensors"), image)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port adds this walk (upstream has none): the generator's streams
    /// are deterministic and the BF16 rounding is exact.
    #[test]
    fn the_generated_streams_repeat_and_round_exactly() {
        assert_eq!(splitmix64(0), splitmix64(0));
        assert_ne!(splitmix64(0), splitmix64(1));
        assert_eq!(fnv1a("hidden"), fnv1a("hidden"));
        let r = Recipe { levels: 127, exp: 4, offset: 0.0 };
        assert_eq!(grid("hidden", 7, r), grid("hidden", 7, r));
        assert_ne!(grid("hidden", 7, r), grid("hidden", 8, r));
        assert_eq!(bits(1.0), 0x3F80);
        assert_eq!(value("residual_gate", &[], 0), -2.0);
        assert_eq!(value("residual_gate", &[], 99), -2.0);
        assert_eq!(hidden().len(), ROWS * CFG.hidden_size as usize);
        assert_eq!(table().len(), VOCAB as usize * CFG.hidden_size as usize * 2);
        assert!(table()[..CFG.hidden_size as usize * 2].iter().all(|&b| b == 0));
        let ids = ids();
        assert_eq!(ids.len(), ROWS);
        assert_eq!(ids[ZERO_TOKEN_ROW], 0);
        assert!(ids.iter().enumerate().all(|(i, &t)| i == ZERO_TOKEN_ROW || (1..VOCAB).contains(&t)));
    }
}
