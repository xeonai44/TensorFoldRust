//! Test-owned valid state corpora, with short images and no shared blocks,
//! for startup and allocation faults.
//!
//! Port of `zig/src/core/rows_scale_fixture.zig` (61 lines), test-only.
//! The port keeps the fixture's `Fake` handle and writes state files through
//! `rows_file::Writer` directly, as upstream does.

use crate::rows_fake::Fake;
use crate::rows_store::{self, Options, Rows};
use tensorfold_core::rows_chain;
use tensorfold_core::rows_file;
use tensorfold_core::rows_image;

/// A fresh root for a scale corpus and its fake family.
pub struct Fixture {
    pub root: String,
    pub f: Fake,
}

impl Fixture {
    /// A corpus under a fresh root.
    ///
    /// Upstream: `rows_scale_fixture.zig:11  pub fn init`.
    pub fn init(tag: &str) -> Fixture {
        let root = std::env::temp_dir().join(format!(
            "tf-rows-scale-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        Fixture {
            root: root.to_string_lossy().into_owned(),
            f: Fake::default(),
        }
    }

    /// Removes the root.
    ///
    /// Upstream: `rows_scale_fixture.zig:17  pub fn close`.
    pub fn close(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }

    /// The corpus store's options.
    ///
    /// Upstream: `rows_scale_fixture.zig:22  pub fn options`.
    pub fn options(&self) -> Options {
        Options {
            root: self.root.clone(),
            identity: 7,
            cap: 1 << 40,
            floor: 0,
            daily: 1 << 40,
            lookahead: 1,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        }
    }

    /// `count` states of 65 tokens at position 64, each written as its own
    /// state file with the fake's short image payload.
    ///
    /// Upstream: `rows_scale_fixture.zig:27  pub fn seed`.
    pub fn seed(&mut self, count: usize) {
        let mut fam = self.f.clone();
        let r = Rows::open(&mut fam, self.options()).unwrap();
        let parts = self.f.layout(64);
        let mut ranges = Vec::new();
        rows_image::own_ranges(&parts, 64, rows_store::BLOCK_TOKENS, &mut ranges);
        let payload_len = rows_image::total(&ranges) as usize;
        let mut tokens = [17u32; 65];
        for i in 0..count {
            tokens[0] = (i + 1) as u32;
            let mut payload = vec![0u8; payload_len];
            self.f.with(|x| {
                x.prompt = tokens.to_vec();
                x.at = 64;
            });
            {
                let inner = self.f.0.borrow();
                Fake::build(&inner, 64, &mut payload);
            }
            let name = rows_chain::state(r.keying, &tokens, &[], &[], 64);
            let hex = rows_chain::hex(&rows_chain::stem(name));
            let stem = std::str::from_utf8(&hex).unwrap();
            let mut w = rows_file::Writer::open(&r.dir, stem, ".st").unwrap();
            w.append(&payload).unwrap();
            let counts = [65u32, 0, 0];
            let mut cb = Vec::new();
            for c in counts {
                cb.extend_from_slice(&c.to_ne_bytes());
            }
            let mut tb = Vec::new();
            for t in tokens {
                tb.extend_from_slice(&t.to_ne_bytes());
            }
            let trailer = rows_file::Trailer {
                kind: rows_file::Kind::State.code(),
                name,
                at: 64,
                block: rows_store::BLOCK_TOKENS,
                ..rows_file::Trailer::default()
            };
            w.finish(trailer, &[&cb, &tb], false).unwrap();
        }
        self.f.with(|x| x.prompt.clear());
    }

    /// The states a fresh open finds.
    ///
    /// Upstream: `rows_scale_fixture.zig:57  pub fn files`.
    pub fn files(&mut self) -> usize {
        let mut fam = self.f.clone();
        let r = Rows::open(&mut fam, self.options()).unwrap();
        r.states.len()
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt_cache::Snapshots;

    /// The port-added walk seeds a small corpus, opens it and reads a state
    /// back through the fake.
    #[test]
    fn a_scale_corpus_seeds_valid_states_and_restores_one() {
        let mut x = Fixture::init("fixture-walk");
        x.seed(3);
        assert_eq!(3, x.files());
        let mut fam = x.f.clone();
        let mut r = Rows::open(&mut fam, x.options()).unwrap();
        let saved = crate::rows_read::read(&mut r, &mut fam, 0).unwrap();
        fam.drop_saved(saved);
        let _ = Snapshots::bytes(&x.f, 64);
        x.close();
    }
}
