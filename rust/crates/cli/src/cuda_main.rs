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

/// The CUDA binary's usage table (up to the newline before `;`).
///
/// Upstream: `cuda_main.zig:23  const usage`.
pub const USAGE: &str = "\
usage: tensorfold run MODEL --tokens ID,ID,... [--max-tokens N] [--no-drafts] [--report PATH] [--kernels DIR|native] [--device N]
         [--temperature T] [--top-k K] [--top-p P] [--min-p M] [--seed S]   (temperature 0: greedy)
         [--context N] [--ignore-eos] [--eager] [--costs MS1,...,MSW,LEVEL]   (W window rows: 32 for a latent MoE, else 16)
         [--loops N]   (a Dory checkpoint: passes over its recurrent block, 1-4; default its n_recurrent_loops)
         [--carveout]   (KV caches in GB10's display memory first; also TF_CUDA_CARVEOUT=1,
         sized by TF_CUDA_CARVEOUT_MIB (default 1792), card TF_DRM_CARD (default /dev/dri/card0),
         source TF_CUDA_CARVEOUT_SOURCE: drm (default) or daemon, whose socket is TF_CUDA_CARVEOUT_SOCKET and whose
         key is TF_CUDA_CARVEOUT_KEY or the first line of TF_CUDA_CARVEOUT_KEY_FILE)
         [--tokens-file PATH] [--segments N]   (N whole 2048-row prompt chunks a call as staggered segments,
         1-4; default TF_CUDA_SEGMENTS, else 1)
       tensorfold segments MODEL IDS_FILE... [--counts 1,2,3,4] [--repeat N] [--max-tokens N] [--profile]
                (each prompt prefilled at every segment count, interleaved: state hashes, prompt and decode speed)
       tensorfold check-weights MODEL DIGESTS.json [--kernels DIR]
       tensorfold teacher MODEL TEACHER.json [--dump DIR] [--kernels DIR]
       tensorfold prefill MODEL PROMPTS.json NAME [--dump DIR] [--kernels DIR]
       tensorfold rounds MODEL --tokens ID,... [--max-tokens N]   (GPU ms a serial and a window graph round)
       tensorfold check-draws MODEL FIXTURES_DIR   (MTP draws against the lane fixtures)
       tensorfold shared-widths MODEL PROMPTS.json --streams N [--max-tokens N] [sampling as run]
                (N streams' continuations as shared windows of varying splits against serial, 2 <= N <= 8; 16 wide)
       tensorfold check-kernels MODEL   (lane_gemv and the forked MoE against the kernels they replace, real weights)
       tensorfold train-check MODEL   (Sliding Weights' gradients against the forward by finite differences)
       tensorfold check-precision MODEL --tokens ID,... --dump DIR   (ModelOpt projections against fp64 and NVIDIA's math)
       tensorfold margins MODEL --tokens ID,... --gold ID,...   (a gold reply teacher-forced: where argmax differs)
       tensorfold digest MODEL   (every byte of the checkpoint hashed, as a tensor-parallel rank checks it at load)
";

/// Host preflight for the CUDA binary's check commands: validates the
/// subcommand shape, then names the live CUDA engine gap.
///
/// Upstream: `cuda_main.zig:298-307 main` (command dispatch; the engine is
/// opened before these checks at `:209`).
///
/// # Errors
/// The writers' I/O error.
pub fn host_command(
    args: &[&str],
    out: &mut dyn std::io::Write,
    err: &mut dyn std::io::Write,
) -> std::io::Result<u8> {
    let _ = out;
    if args.is_empty() || !matches!(args[0], "check-kernels" | "shared-widths" | "train-check") {
        err.write_all(USAGE.as_bytes())?;
        return Ok(2);
    }
    let need = if args[0] == "shared-widths" { 3 } else { 2 };
    if args.len() < need {
        err.write_all(USAGE.as_bytes())?;
        return Ok(2);
    }
    if args[0] == "shared-widths" {
        let mut i = 3;
        while i < args.len() {
            if args[i] == "--streams" {
                let Some(value) = args.get(i + 1) else {
                    err.write_all(USAGE.as_bytes())?;
                    return Ok(2);
                };
                let Ok(streams) = value.parse::<usize>() else {
                    err.write_all(USAGE.as_bytes())?;
                    return Ok(2);
                };
                if !crate::cuda_shared_checks::valid_streams(streams, true) {
                    err.write_all(USAGE.as_bytes())?;
                    return Ok(2);
                }
                i += 2;
            } else {
                i += 1;
            }
        }
    }
    writeln!(
        err,
        "tensorfold cuda-main: the live CUDA engine is not available in this build"
    )?;
    Ok(1)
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

    /// Port-added: the CUDA check host shell prints usage for missing/unknown
    /// commands and names the live-engine gap for `check-kernels`,
    /// `shared-widths` and `train-check` (upstream `cuda_main.zig:298-307`).
    #[test]
    fn host_command_validates_check_shapes_and_refuses_the_live_engine() {
        for args in [
            vec![],
            vec!["bogus"],
            vec!["check-kernels"],
            vec!["train-check"],
            vec!["shared-widths", "m"],
            vec!["shared-widths", "m", "p.json", "--streams"],
            vec!["shared-widths", "m", "p.json", "--streams", "x"],
            vec!["shared-widths", "m", "p.json", "--streams", "1"],
            vec!["shared-widths", "m", "p.json", "--streams", "17"],
        ] {
            let mut out = Vec::new();
            let mut err = Vec::new();
            assert_eq!(host_command(&args, &mut out, &mut err).unwrap(), 2, "{args:?}");
            assert!(String::from_utf8(err).unwrap().starts_with("usage: tensorfold run MODEL"));
        }
        for args in [
            vec!["check-kernels", "model"],
            vec!["train-check", "model"],
            vec!["shared-widths", "model", "prompts.json", "--streams", "4"],
            vec!["shared-widths", "model", "prompts.json"],
        ] {
            let mut out = Vec::new();
            let mut err = Vec::new();
            assert_eq!(host_command(&args, &mut out, &mut err).unwrap(), 1, "{args:?}");
            assert!(String::from_utf8(err)
                .unwrap()
                .contains("live CUDA engine is not available"));
        }
        assert!(USAGE.contains("tensorfold check-kernels MODEL"));
    }
}
