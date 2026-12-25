//! Speech reply metadata headers (`X-Cfg-Gamma`, redraw and register counters).
//!
//! Port of `zig/src/server/speech_metadata.zig` (29 lines). The Zig `Conn`
//! header sink becomes a `Vec` of `(name, value)` pairs.

/// Upstream: `Metadata` (speech_metadata.zig:4).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Metadata {
    pub enabled: bool,
    pub redraws: u8,
    pub register_on: bool,
    pub register_tripped: bool,
    pub register_redrawn: bool,
    pub cfg_gamma: Option<f32>,
}

impl Metadata {
    /// Upstream: `add` (speech_metadata.zig:12).
    pub fn add(&self, out: &mut Vec<(String, String)>) {
        if let Some(gamma) = self.cfg_gamma {
            out.push(("X-Cfg-Gamma".to_string(), format_gamma(gamma)));
        }
        if !self.enabled {
            return;
        }
        out.push(("X-Silence-Redraws".to_string(), self.redraws.to_string()));
    }

    /// Upstream: `addWhole` (speech_metadata.zig:22).
    pub fn add_whole(&self, out: &mut Vec<(String, String)>) {
        self.add(out);
        if self.register_on {
            out.push((
                "X-Register-Trip".to_string(),
                if self.register_tripped { "1" } else { "0" }.to_string(),
            ));
            out.push((
                "X-Register-Redraws".to_string(),
                if self.register_redrawn { "1" } else { "0" }.to_string(),
            ));
        }
    }
}

/// Zig's `{d}` of an f32: shortest decimal without an exponent for ordinary
/// values.
fn format_gamma(gamma: f32) -> String {
    if gamma.is_nan() {
        return "nan".to_string();
    }
    if gamma.is_infinite() {
        return if gamma > 0.0 { "inf".to_string() } else { "-inf".to_string() };
    }
    gamma.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: header names and values follow the upstream order.
    #[test]
    fn headers_carry_gamma_only_when_set_and_register_flags_for_whole_replies() {
        let mut out = Vec::new();
        Metadata {
            enabled: true,
            redraws: 2,
            cfg_gamma: Some(1.5),
            ..Metadata::default()
        }
        .add(&mut out);
        assert_eq!(
            out,
            vec![
                ("X-Cfg-Gamma".to_string(), "1.5".to_string()),
                ("X-Silence-Redraws".to_string(), "2".to_string()),
            ]
        );
        let mut whole = Vec::new();
        Metadata {
            enabled: true,
            redraws: 0,
            register_on: true,
            register_tripped: true,
            register_redrawn: false,
            cfg_gamma: None,
        }
        .add_whole(&mut whole);
        assert_eq!(
            whole,
            vec![
                ("X-Silence-Redraws".to_string(), "0".to_string()),
                ("X-Register-Trip".to_string(), "1".to_string()),
                ("X-Register-Redraws".to_string(), "0".to_string()),
            ]
        );
        let mut off = Vec::new();
        Metadata::default().add(&mut off);
        assert!(off.is_empty());
    }
}
