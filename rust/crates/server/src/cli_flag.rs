//! The shape of one serve flag: its name, how it takes its value and what
//! this binary honours.
//!
//! Port of `zig/src/server/cli_flag.zig` (24 lines).

/// How a flag takes its value (cli_flag.zig:3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    /// `--flag VALUE` or `--flag=VALUE`.
    #[default]
    Value,
    /// `--flag`.
    StoreTrue,
    /// Repeatable `--flag VALUE`.
    Append,
}

/// One serve flag (cli_flag.zig:9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flag<'a> {
    pub name: &'a str,
    pub kind: Kind,
    /// argparse's choices; empty: any value of the flag's type.
    pub choices: &'a [&'a str],
    /// This binary honours the flag (and lists it in `capabilities`).
    pub native: bool,
    /// Listed in `capabilities`.
    pub advertised: bool,
    /// The values it honours when only some of the choices.
    pub native_values: Option<&'a [&'a str]>,
    /// The value names a file or folder (a config file's relative one is read
    /// from that file's folder).
    pub path: bool,
}

impl Default for Flag<'_> {
    fn default() -> Self {
        Flag {
            name: "",
            kind: Kind::Value,
            choices: &[],
            native: false,
            advertised: true,
            native_values: None,
            path: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The default shape is a plain, advertised, non-native value flag.
    #[test]
    fn the_default_flag_shape() {
        let f = Flag::default();
        assert_eq!(f.name, "");
        assert_eq!(f.kind, Kind::Value);
        assert!(f.choices.is_empty());
        assert!(!f.native);
        assert!(f.advertised);
        assert_eq!(f.native_values, None);
        assert!(!f.path);
        let g = Flag {
            name: "--context",
            kind: Kind::StoreTrue,
            native: true,
            ..Flag::default()
        };
        assert_eq!(g.kind, Kind::StoreTrue);
        assert!(g.native);
    }
}
