//! `joint_head_config.json`: the JointSchemaHead constructor's arguments,
//! every field read and checked.
//!
//! Port of `zig/src/core/joint_schema/config.zig` (114 lines).

use serde_json::Value;

/// The head's geometry.
///
/// Upstream: `config.zig:4  pub const Config`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Config {
    pub hidden_size: u32,
    pub width: u32,
    pub routing_layers: u32,
    pub layers: u32,
    pub heads: u32,
    pub feedforward: u32,
}

impl Config {
    /// Cloudflare/clef-flash's head: the only shape the device head serves.
    ///
    /// Upstream: `config.zig:13  pub const clef_flash`.
    pub const CLEF_FLASH: Config = Config {
        hidden_size: 4096,
        width: 1024,
        routing_layers: 2,
        layers: 4,
        heads: 16,
        feedforward: 4096,
    };

    /// Upstream: `config.zig:15  pub fn headDim`.
    pub fn head_dim(&self) -> u32 {
        self.width / self.heads
    }

    /// Upstream: `config.zig:19  pub fn eql` (`std.meta.eql` is the derived
    /// equality here).
    pub fn eql(&self, o: &Config) -> bool {
        self == o
    }
}

/// A refusal's reason, naming the field or tensor.
///
/// Upstream: `config.zig:25  pub const Problem` (a fixed buffer; the port
/// owns a String).
#[derive(Clone, Debug, Default)]
pub struct Problem {
    pub text: String,
}

impl Problem {
    /// Upstream: `config.zig:29  pub fn set`.
    pub fn set(&mut self, text: impl Into<String>) {
        self.text = text.into();
    }
}

/// Why a config was refused.
///
/// Upstream: `error.BadConfig`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadConfig,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadConfig")
    }
}

impl std::error::Error for Error {}

const FIELDS: [&str; 6] =
    ["hidden_size", "width", "routing_layers", "layers", "heads", "feedforward"];

/// The config's fields; anything unknown, missing, not a positive integer, or
/// heads not dividing width, refused.
///
/// Upstream: `config.zig:37  pub fn parse`.
///
/// # Errors
/// [`Error::BadConfig`], with `problem` naming the field.
pub fn parse(text: &str, problem: &mut Problem) -> Result<Config, Error> {
    let Ok(doc) = serde_json::from_str::<Value>(text) else {
        problem.set("joint_head_config.json is not JSON");
        return Err(Error::BadConfig);
    };
    let Value::Object(object) = &doc else {
        problem.set("joint_head_config.json is not an object");
        return Err(Error::BadConfig);
    };
    for (name, value) in object {
        if FIELDS.contains(&name.as_str()) {
            continue;
        }
        // JointSchemaHead also takes dropout, which eval() leaves unused: a
        // probability in [0, 1]
        if name == "dropout" && probability(value) {
            continue;
        }
        problem.set(format!("joint_head_config.json: unknown or bad field \"{name}\""));
        return Err(Error::BadConfig);
    }
    let c = Config {
        hidden_size: field(object, "hidden_size", problem)?,
        width: field(object, "width", problem)?,
        routing_layers: field(object, "routing_layers", problem)?,
        layers: field(object, "layers", problem)?,
        heads: field(object, "heads", problem)?,
        feedforward: field(object, "feedforward", problem)?,
    };
    if c.width % c.heads != 0 {
        problem.set(format!(
            "joint_head_config.json: width {} is not divisible by heads {}",
            c.width, c.heads
        ));
        return Err(Error::BadConfig);
    }
    Ok(c)
}

/// One positive field, at most 2^20.
fn field(
    object: &serde_json::Map<String, Value>,
    name: &str,
    problem: &mut Problem,
) -> Result<u32, Error> {
    let Some(v) = object.get(name) else {
        problem.set(format!("joint_head_config.json: missing \"{name}\""));
        return Err(Error::BadConfig);
    };
    match v.as_i64() {
        Some(i) if (1..=1_048_576).contains(&i) => Ok(i as u32),
        _ => {
            problem.set(format!(
                "joint_head_config.json: \"{name}\" must be an integer from 1 to 2^20"
            ));
            Err(Error::BadConfig)
        }
    }
}

fn probability(v: &Value) -> bool {
    v.as_f64().is_some_and(|x| (0.0..=1.0).contains(&x))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `config.zig:87`: Clef-Flash's fields, and each refusal names its
    /// field.
    #[test]
    fn clef_flashs_fields_and_each_refusal_names_its_field() {
        let mut p = Problem::default();
        let release = "{\"hidden_size\": 4096, \"width\": 1024, \"routing_layers\": 2, \"layers\": 4, \"heads\": 16, \"feedforward\": 4096}";
        let c = parse(release, &mut p).unwrap();
        assert!(c.eql(&Config::CLEF_FLASH));
        assert_eq!(c.head_dim(), 64);
        let tiny = "{\"hidden_size\":128,\"width\":32,\"routing_layers\":2,\"layers\":4,\"heads\":4,\"feedforward\":128,\"dropout\":0.1}";
        assert!(!parse(tiny, &mut p).unwrap().eql(&Config::CLEF_FLASH));
        let bad = [
            (
                "{\"hidden_size\":4096,\"width\":1024,\"routing_layers\":2,\"layers\":4,\"heads\":16}",
                "missing \"feedforward\"",
            ),
            (
                "{\"hidden_size\":4096,\"width\":1024,\"routing_layers\":2,\"layers\":4,\"heads\":16,\"feedforward\":4096,\"bias\":1}",
                "\"bias\"",
            ),
            (
                "{\"hidden_size\":4096,\"width\":1000,\"routing_layers\":2,\"layers\":4,\"heads\":16,\"feedforward\":4096}",
                "not divisible",
            ),
            (
                "{\"hidden_size\":4096.0,\"width\":1024,\"routing_layers\":2,\"layers\":4,\"heads\":16,\"feedforward\":4096}",
                "\"hidden_size\" must",
            ),
            (
                "{\"hidden_size\":4096,\"width\":1024,\"routing_layers\":0,\"layers\":4,\"heads\":16,\"feedforward\":4096}",
                "\"routing_layers\" must",
            ),
            (
                "{\"hidden_size\":4096,\"width\":1024,\"routing_layers\":2,\"layers\":true,\"heads\":16,\"feedforward\":4096}",
                "\"layers\" must",
            ),
            (
                "{\"hidden_size\":4096,\"width\":1024,\"routing_layers\":2,\"layers\":4,\"heads\":16,\"feedforward\":4096,\"dropout\":2}",
                "\"dropout\"",
            ),
            ("[1]", "not an object"),
            ("{", "not JSON"),
        ];
        for (text, want) in bad {
            assert_eq!(parse(text, &mut p), Err(Error::BadConfig), "for {text}");
            assert!(p.text.contains(want), "refusal {:?} lacks {want:?}", p.text);
        }
    }
}
