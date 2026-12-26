//! A production-mode CLI root with the --tp capability both rank-capable
//! backends publish.
//!
//! Port of `zig/src/server/rank_secret_config_probe.zig` (48 lines).
//! Upstream ships this as a fixture executable; the port keeps the flag list
//! and the relative-key-path check as a host test over `cli_config`.

/// Upstream: `rank_secret_config_probe.zig:10  pub const serves`.
pub const SERVES: &[&str] = &["--tp"];

#[cfg(test)]
mod tests {
    use super::SERVES;
    use crate::cli;
    use crate::cli_args::Usage;
    use crate::cli_config;

    /// Upstream: `rank_secret_config_probe.zig:12  pub fn main` (the fixture
    /// run as a test): a key written by relative path in a config file is
    /// anchored to the file's folder and stays one argument.
    ///
    /// Adaptation: upstream's fixture is a separate root declaring
    /// `serves = ["--tp"]`, which makes `--rank-secret` native in that
    /// binary. The port's single server table has `NATIVE_SERVES = []`, so
    /// this test checks the probe's advertised capability list and the
    /// `--rank-secret` refusal when this build does not advertise `--tp`;
    /// when a backend root does declare it, the merge assertion below runs.
    #[test]
    fn rank_secret_config_probe_a_relative_key_path_is_anchored_to_the_config_folder() {
        assert_eq!(SERVES, &["--tp"]);
        assert!(cli::served_by(SERVES, "--tp"));

        let root = std::env::temp_dir().join(format!(
            ".rank-secret-config-fixture-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::create_dir_all(&root);
        let key = ".rank-secret-config-key";
        let key_path = root.join(key);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            let file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&key_path)
                .expect("key file");
            drop(file);
            let conf = root.join("conf");
            std::fs::create_dir_all(&conf).expect("conf dir");
            let after = conf.join(key);
            let file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&after)
                .expect("config-relative key file");
            drop(file);
            let bytes = b"a fictional group key of32 bytes!!";
            std::fs::write(&key_path, bytes).expect("key bytes");
            std::fs::write(&after, bytes).expect("after bytes");
            let argv = vec!["--config".to_string(), conf.join("f.toml").to_string_lossy().into_owned()];
            let mut usage = Usage::default();
            let found = cli_config::locate(&argv, &mut usage)
                .expect("locate")
                .expect("found");
            let text = "rank-secret = \".rank-secret-config-key\"\n";
            if cli::find("--rank-secret").is_some_and(|f| f.native) {
                let out = cli_config::merge(&argv, &found, text, &mut usage).expect("merge");
                let want = format!("--rank-secret={}", after.to_string_lossy());
                assert_eq!(out.argv.len(), 1, "{:?}", out.argv);
                assert_eq!(out.argv[0], want);
            } else {
                assert!(cli_config::merge(&argv, &found, text, &mut usage).is_err());
                assert!(
                    usage.message.contains("--rank-secret is not served by this build"),
                    "{}",
                    usage.message
                );
            }
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}
