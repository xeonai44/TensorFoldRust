//! Host side of `zig/src/cli/cuda_main.zig` (430 lines): option tokenizers
//! and the CUDA device ordinal selection. The live CUDA engine dispatch,
//! oracle commands and driver/context opening stay with the CUDA host.

use std::collections::HashMap;

/// Segment counts for `segments`, one to four of them. Upstream:
/// `cuda_main.zig:344  const Counts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Counts {
    pub items: [usize; 4],
    pub len: usize,
}

impl Default for Counts {
    fn default() -> Counts {
        Counts {
            items: [1, 2, 3, 4],
            len: 4,
        }
    }
}

impl Counts {
    /// The parsed counts as a slice.
    #[must_use]
    pub fn as_slice(&self) -> &[usize] {
        &self.items[..self.len]
    }
}

/// Upstream: `cuda_main.zig:351  fn parseCounts`.
///
/// # Errors
/// Too many entries, or one that is not a usize.
pub fn parse_counts(text: &str) -> Result<Counts, String> {
    let mut c = Counts {
        items: [0; 4],
        len: 0,
    };
    for t in text.split([',', ' ']).filter(|t| !t.is_empty()) {
        if c.len == c.items.len() {
            return Err("TooManyCounts".into());
        }
        c.items[c.len] = t.parse::<usize>().map_err(|e| e.to_string())?;
        c.len += 1;
    }
    Ok(c)
}

/// Upstream: `cuda_main.zig:363  fn parseFloats`.
///
/// # Errors
/// A token that is not a float.
pub fn parse_floats(text: &str) -> Result<Vec<f64>, String> {
    text.split([',', ' '])
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<f64>().map_err(|e| e.to_string()))
        .collect()
}

/// Upstream: `cuda_main.zig:372  fn parseIds`.
///
/// # Errors
/// A token that is not a u32.
pub fn parse_ids(text: &str) -> Result<Vec<u32>, String> {
    text.split([',', ' '])
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<u32>().map_err(|e| e.to_string()))
        .collect()
}

/// The GPU ordinal `--device` or `TF_CUDA_DEVICE` picks before an engine
/// loads (PR #354); nothing set means 0.
///
/// Upstream: `cuda_main.zig:384  fn deviceOrdinal`.
///
/// # Errors
/// A malformed `TF_CUDA_DEVICE` setting.
pub fn device_ordinal(
    flag: Option<u32>,
    env: Option<&str>,
) -> Result<u32, tensorfold_core::environment::Error> {
    tensorfold_core::environment_read::device(flag, env)
}

/// Reads the device ordinal from an environment map, like upstream's
/// `init.environ_map.get("TF_CUDA_DEVICE")`.
///
/// # Errors
/// A malformed `TF_CUDA_DEVICE` setting.
pub fn device_ordinal_env(
    flag: Option<u32>,
    env: Option<&HashMap<String, String>>,
) -> Result<u32, tensorfold_core::environment::Error> {
    device_ordinal(flag, env.and_then(|m| m.get("TF_CUDA_DEVICE").map(String::as_str)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cuda_main.zig:429  test "the device ordinal comes from
    /// --device, then TF_CUDA_DEVICE, else 0"`.
    #[test]
    fn the_device_ordinal_comes_from_device_then_tf_cuda_device_else_0() {
        assert_eq!(device_ordinal(Some(1), None), Ok(1));
        assert_eq!(device_ordinal(Some(1), Some("7")), Ok(1));
        assert_eq!(device_ordinal(None, Some("3")), Ok(3));
        assert_eq!(device_ordinal(None, None), Ok(0));
        assert_eq!(device_ordinal(None, Some("")), Ok(0));
        assert!(tensorfold_core::environment_read::parse(
            "TF_CUDA_DEVICE",
            Some("4294967296")
        )
        .is_err());
        assert!(device_ordinal(None, Some("4294967296")).is_err());
    }

    /// Port-added: the comma/space tokenizers and count bound mirror the
    /// CUDA command's flag parsing.
    #[test]
    fn flag_tokenizers_parse_and_refuse() {
        assert_eq!(parse_ids("1, 2,3").unwrap(), vec![1, 2, 3]);
        assert!(parse_ids("1,x").is_err());
        assert_eq!(parse_floats("0.5, 1,2.25").unwrap(), vec![0.5, 1.0, 2.25]);
        assert!(parse_floats("nope").is_err());
        let c = parse_counts("1,2, 3").unwrap();
        assert_eq!(c.as_slice(), &[1, 2, 3]);
        assert!(parse_counts("1,2,3,4,5").is_err());
        assert!(parse_counts("1,x").is_err());
        assert_eq!(Counts::default().as_slice(), &[1, 2, 3, 4]);
        let mut env = HashMap::new();
        env.insert("TF_CUDA_DEVICE".into(), "5".into());
        assert_eq!(device_ordinal_env(None, Some(&env)), Ok(5));
    }
}
