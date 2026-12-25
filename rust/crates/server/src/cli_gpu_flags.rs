//! The CUDA build's --device family and the GPU engine's --tp, --mtp,
//! --checkpoint-slots and --policy flags.
//!
//! Port of `zig/src/server/cli_gpu_flags.zig` (152 lines). `--rank-secret`
//! validates the key file's owner-only mode; exporting `TF_RANK_SECRET_FILE`
//! to the process environment is left to the process-level CLI caller.

use crate::cli_args::{Args, Usage, UsageError, fail, float, gib, int};
use tensorfold_engine::open::{EmbeddingResidency, Precision};

/// Upstream: `cli_gpu_flags.zig:18  pub fn cudaFlag`.
///
/// # Errors
/// [`UsageError::Usage`] for an invalid value.
pub fn cuda_flag(
    out: &mut Args,
    name: &str,
    v: &str,
    u: &mut Usage,
) -> Result<bool, UsageError> {
    if name == "--precision" {
        out.precision = Some(Precision::parse(v).ok_or_else(|| {
            u.message = format!("argument --precision: checkpoint or full: '{v}'");
            UsageError::Usage
        })?);
    } else if name == "--device" {
        let n = int(u, name, v)?;
        out.device = Some(u32::try_from(n).map_err(|_| {
            u.message = format!("argument --device: a GPU ordinal from 0: '{v}'");
            UsageError::Usage
        })?);
    } else if name == "--rope-yarn" {
        out.rope_yarn = Some(float(v).ok_or_else(|| {
            u.message = format!("argument --rope-yarn: invalid float value: '{v}'");
            UsageError::Usage
        })?);
    } else if name == "--loops" {
        let n = int(u, name, v)?;
        out.loops = Some(u32::try_from(n).map_err(|_| {
            u.message = format!("argument --loops: a count from 1: '{v}'");
            UsageError::Usage
        })?);
    } else if name == "--segments" {
        let n = int(u, name, v)?;
        if n < 1 {
            return fail(u, format!("argument --segments: a count from 1: '{v}'"));
        }
        out.segments = Some(n.min(i64::from(u32::MAX)) as u32);
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// A rank names one of the `tp` processes; without --tp a CUDA family's
/// world alias may set `tp`, checked there.
///
/// Upstream: `cli_gpu_flags.zig:34  pub fn ranks`.
///
/// # Errors
/// [`UsageError::Usage`] when `--rank` is not below `--tp`.
pub fn ranks(u: &mut Usage, out: &Args) -> Result<(), UsageError> {
    if out.tp_given && out.rank >= out.tp {
        return fail(
            u,
            format!("argument --rank: {} is not below --tp {}", out.rank, out.tp),
        );
    }
    Ok(())
}

/// Check an owner-only rank secret key file (no group/other permissions).
///
/// Upstream: `cli_gpu_flags.zig:57  pub fn gpuFlag`'s `--rank-secret` branch.
///
/// # Errors
/// A message naming the unreadable or unsafe file.
pub fn check_rank_secret(path: &str) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("{}: '{path}'", format_error_name(&e)))?;
    let mode = meta.permissions().mode();
    if !meta.is_file() {
        return Err(format!("NotAFile: '{path}'"));
    }
    if mode & 0o077 != 0 {
        return Err(format!(
            "key file {path} is readable by other users (mode {:o}): use chmod 600",
            mode & 0o7777
        ));
    }
    Ok(())
}

fn format_error_name(e: &std::io::Error) -> String {
    if e.kind() == std::io::ErrorKind::NotFound {
        "FileNotFound".into()
    } else {
        e.to_string()
    }
}

/// The GPU engine's tensor-parallel, MTP, kept-entry and policy flags; false
/// for any other flag.
///
/// Upstream: `cli_gpu_flags.zig:39  pub fn gpuFlag`.
///
/// # Errors
/// [`UsageError::Usage`] for an invalid value.
pub fn gpu_flag(
    out: &mut Args,
    name: &str,
    v: &str,
    u: &mut Usage,
) -> Result<bool, UsageError> {
    match name {
        "--tp" => {
            let n = int(u, name, v)?;
            if !(1..=64).contains(&n) {
                return fail(u, format!("argument --tp: a world from 1 to 64: '{v}'"));
            }
            out.tp = n as u32;
            out.tp_given = true;
        }
        "--pp" => {
            let n = int(u, name, v)?;
            if !(1..=64).contains(&n) {
                return fail(u, format!("argument --pp: a stage count from 1 to 64: '{v}'"));
            }
            if n > 1 {
                return fail(
                    u,
                    "argument --pp: pipeline stages are not served yet (#2005); serve with --pp 1"
                        .into(),
                );
            }
        }
        "--rank" => {
            let n = int(u, name, v)?;
            out.rank = u32::try_from(n).map_err(|_| {
                u.message = format!("argument --rank: a rank from 0: '{v}'");
                UsageError::Usage
            })?;
            out.rank_given = true;
        }
        "--master" => out.master = v.to_string(),
        "--master-port" => {
            let p = int(u, name, v)?;
            if !(0..=65535).contains(&p) {
                return fail(u, format!("argument --master-port: invalid port: '{v}'"));
            }
            out.master_port = p as u16;
        }
        "--rank-secret" => {
            if let Err(why) = check_rank_secret(v) {
                return fail(u, format!("argument --rank-secret: {why}: '{v}'"));
            }
        }
        "--embedding-residency" => {
            out.embedding_residency = Some(EmbeddingResidency::parse(v).ok_or_else(|| {
                u.message =
                    format!("argument --embedding-residency: auto, device, or host: '{v}'");
                UsageError::Usage
            })?);
        }
        "--mtp-drafts" => {
            let n = int(u, name, v)?;
            if !(0..=64).contains(&n) {
                return fail(
                    u,
                    format!("argument --mtp-drafts: a count from 0 to 64: '{v}'"),
                );
            }
            out.mtp_drafts = Some(n as u32);
        }
        "--mtp-confidence" => {
            let c = float(v).ok_or_else(|| {
                u.message = format!("argument --mtp-confidence: invalid float value: '{v}'");
                UsageError::Usage
            })?;
            if !(0.0..=1.0).contains(&c) {
                return fail(
                    u,
                    format!("argument --mtp-confidence: a probability in [0, 1]: '{v}'"),
                );
            }
            out.mtp_confidence = Some(c);
        }
        "--checkpoint-slots" => {
            let n = int(u, name, v)?;
            if n < 0 {
                return fail(
                    u,
                    format!("argument --checkpoint-slots: a count from 0: '{v}'"),
                );
            }
            out.checkpoint_slots = Some(n);
        }
        "--spill-gib" => out.spill_gib = Some(gib(u, name, v)?),
        "--policy" => {
            if !v.contains('=') {
                return fail(u, format!("argument --policy: expected key=value: '{v}'"));
            }
            out.policy = if out.policy.is_empty() {
                v.to_string()
            } else {
                format!("{},{}", out.policy, v)
            };
        }
        _ => return Ok(false),
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cli_gpu_flags.zig:84  test "--tp takes 1 to 64 and marks itself given; --pp takes 1 until stages serve; --rank marks itself given"`.
    #[test]
    fn tp_takes_1_to_64_and_marks_itself_given_pp_takes_1_until_stages_serve_rank_marks_itself_given() {
        let mut u = Usage::default();
        let mut args = Args::default();
        assert!(!args.tp_given && !args.rank_given);
        assert_eq!(gpu_flag(&mut args, "--tp", "3", &mut u), Ok(true));
        assert_eq!(args.tp, 3);
        assert!(args.tp_given && !args.rank_given);
        assert_eq!(gpu_flag(&mut args, "--rank", "2", &mut u), Ok(true));
        assert!(args.rank_given);
        ranks(&mut u, &args).unwrap();
        ranks(&mut u, &Args { rank: 2, rank_given: true, ..Args::default() }).unwrap();
        assert_eq!(
            ranks(
                &mut u,
                &Args { tp: 2, tp_given: true, rank: 2, rank_given: true, ..Args::default() }
            ),
            Err(UsageError::Usage)
        );
        assert_eq!(gpu_flag(&mut args, "--tp", "64", &mut u), Ok(true));
        assert_eq!(gpu_flag(&mut args, "--pp", "1", &mut u), Ok(true));
        for (name, value) in [("--tp", "0"), ("--tp", "65"), ("--pp", "0"), ("--pp", "2"), ("--pp", "65")] {
            let mut a = Args::default();
            assert_eq!(gpu_flag(&mut a, name, value, &mut u), Err(UsageError::Usage));
        }
    }

    /// Upstream: `cli_gpu_flags.zig:109  test "security: --rank-secret takes only a key file its owner alone can read, and names it for every rank link"` (the mode-bit half; setting the process env is left to the CLI caller).
    #[test]
    fn security_rank_secret_takes_only_a_key_file_its_owner_alone_can_read() {
        use std::os::unix::fs::PermissionsExt;
        let path = std::env::temp_dir().join(format!("tf-rank-secret-flag-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        for mode in [0o644u32, 0o600] {
            std::fs::write(&path, b"0123456789abcdef0123456789abcdef0123\n").unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
            let mut a = Args::default();
            let mut u = Usage::default();
            let r = gpu_flag(&mut a, "--rank-secret", path.to_str().unwrap(), &mut u);
            if mode == 0o600 {
                assert_eq!(r, Ok(true));
            } else {
                assert_eq!(r, Err(UsageError::Usage));
                assert!(u.message.contains("chmod 600"), "{}", u.message);
            }
        }
        let mut a = Args::default();
        let mut u = Usage::default();
        assert_eq!(
            gpu_flag(&mut a, "--rank-secret", "/nonexistent/rank-secret", &mut u),
            Err(UsageError::Usage)
        );
        let _ = std::fs::remove_file(&path);
    }

    /// Upstream: `cli_gpu_flags.zig:141  test "--embedding-residency accepts only auto, device, or host and reaches the native request"`.
    #[test]
    fn embedding_residency_accepts_only_auto_device_or_host() {
        let mut u = Usage::default();
        let mut args = Args::default();
        assert_eq!(gpu_flag(&mut args, "--embedding-residency", "host", &mut u), Ok(true));
        assert_eq!(args.embedding_residency, Some(EmbeddingResidency::Host));
        assert_eq!(
            gpu_flag(&mut args, "--embedding-residency", "pinned", &mut u),
            Err(UsageError::Usage)
        );
        assert_eq!(
            u.message,
            "argument --embedding-residency: auto, device, or host: 'pinned'"
        );
        let mut a = Args::default();
        assert_eq!(cuda_flag(&mut a, "--precision", "full", &mut u), Ok(true));
        assert_eq!(a.precision, Some(Precision::Full));
        assert_eq!(cuda_flag(&mut a, "--precision", "bad", &mut u), Err(UsageError::Usage));
    }
}
