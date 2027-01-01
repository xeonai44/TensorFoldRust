//! MiniMax-M3.1-Flash's host sampler rule and draw-launch metadata.
//!
//! Port of the host half of `zig/src/families/minimax_m3/cuda_sampler.zig`
//! (183 lines): the request rule (`check`, `rule`), the sampler's storage and
//! launch arguments, the draw/mask/logprob launch geometry and the gather
//! copy jobs. The CUDA driver calls (`cuda.Module.load`, buffer uploads,
//! `cuda.launch.launch`, NCCL broadcasts, `cuMemcpyDtoDAsync_v2`) need a
//! device and stay gaps.

use tensorfold_lanes::Sampling;
use tensorfold_lanes::gpu_rule::{self, Rule};

/// The request's rule as the engine runs it: `None` (or temperature 0) decodes
/// greedily.
///
/// Upstream: `cuda_sampler.zig:12  pub fn check`.
#[must_use]
pub fn check(s: Option<Sampling>) -> Option<Sampling> {
    let x = s?;
    if x.temperature > 0.0 { Some(x) } else { None }
}

/// The rule `sample.cu` reads for `s` (the lanes GPU rule in the CUDA layout).
///
/// Upstream: `cuda_sampler.zig:20  pub fn rule`.
#[must_use]
pub fn rule(s: Sampling) -> Rule {
    gpu_rule::rule(s)
}

/// A rank's logits rows: bf16 `[rows][its vocabulary span]`.
///
/// Upstream: `cuda_sampler.zig:25  pub const Local`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Local {
    pub rank: usize,
    pub logits: u64,
}

/// One uploaded kernel argument: its byte width and integer value.
///
/// Upstream: `cuda.Args.add` / `Args.integer` (`cuda_sampler.zig:64`-`:72`,
/// `:176`-`:181`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arg {
    pub size: u8,
    pub value: u64,
}

impl Arg {
    /// The argument's integer value.
    ///
    /// Upstream: `cuda_sampler.zig:181  args.integer(i)`.
    #[must_use]
    pub fn integer(self) -> u64 {
        self.value
    }
}

/// The sampler's device storage, as host layout: bf16 `[rows][vocab]` rows in
/// place, the rule, the draw metadata and the drawn tokens.
///
/// Upstream: `cuda_sampler.zig:27  pub const Sampler` (its buffers and the
/// `init` allocation sizes at `:40`-`:54`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sampler {
    /// bf16 `[rows][vocab]`: every rank's columns in place.
    pub full: u64,
    /// The `Rule` bytes.
    pub rule: u64,
    /// 16 bytes of metadata (`first - 1, 0, 0, 0`).
    pub meta: u64,
    /// `rows` u32 tokens.
    pub tok: u64,
    pub vocab: usize,
    pub rows: usize,
}

impl Sampler {
    /// The buffers `init` allocates, in order: `full`, `rule`, `meta`, `tok`.
    /// There is no probability output buffer.
    ///
    /// Upstream: `cuda_sampler.zig:46`-`:52` and `:166` ("PROB output is
    /// absent from storage and launch").
    pub const STORAGE_FIELDS: [&str; 4] = ["full", "rule", "meta", "tok"];
    /// `@sizeOf(cuda.sample.Rule)` (`cuda/sample.zig:22`).
    pub const RULE_BYTES: usize = core::mem::size_of::<Rule>();
    /// The metadata buffer's bytes (`cuda_sampler.zig:50`).
    pub const META_BYTES: usize = 16;

    /// `rows * vocab * 2` bytes of bf16 rows.
    ///
    /// Upstream: `cuda_sampler.zig:46`.
    #[must_use]
    pub fn full_bytes(&self) -> usize {
        self.rows * self.vocab * 2
    }

    /// `rows * 4` bytes of u32 tokens.
    ///
    /// Upstream: `cuda_sampler.zig:52`.
    #[must_use]
    pub fn tok_bytes(&self) -> usize {
        self.rows * 4
    }

    /// The seven arguments `appendDrawArgs` adds: `full`, `vocab`, `rule`,
    /// `meta`, `0` (i32), `tok`, `0` (u64).
    ///
    /// Upstream: `cuda_sampler.zig:64  pub fn appendDrawArgs`.
    #[must_use]
    pub fn append_draw_args(&self) -> [Arg; 7] {
        [
            Arg {
                size: 8,
                value: self.full,
            },
            Arg {
                size: 4,
                value: self.vocab as u64,
            },
            Arg {
                size: 8,
                value: self.rule,
            },
            Arg {
                size: 8,
                value: self.meta,
            },
            Arg { size: 4, value: 0 },
            Arg {
                size: 8,
                value: self.tok,
            },
            Arg { size: 8, value: 0 },
        ]
    }
}

/// One launched grid and block.
///
/// Upstream: `cuda.launch.launch`'s `.grid`/`.block` (`cuda_sampler.zig:88`,
/// `:113`, `:125`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch {
    pub grid_x: u32,
    pub block_x: u32,
}

/// The draw metadata `drawFull` uploads: `[first - 1, 0, 0, 0]` (row `r` keys
/// `meta[0] + r + 1`), or `None` when `first < 1` or does not fit an i32.
///
/// Upstream: `cuda_sampler.zig:84`.
#[must_use]
pub fn draw_meta(first: u64) -> Option<[i32; 4]> {
    if first < 1 {
        return None;
    }
    let base = i32::try_from(first - 1).ok()?;
    Some([base, 0, 0, 0])
}

/// `drawFull`'s launch: one row a grid step, 1024 threads.
///
/// Upstream: `cuda_sampler.zig:88`.
#[must_use]
pub fn draw_launch(rows: usize) -> Launch {
    Launch {
        grid_x: rows as u32,
        block_x: 1024,
    }
}

/// The args of `drawFull`'s `tf_draw` launch: the sampler's fixed arguments
/// followed by none (the metadata is uploaded separately).
///
/// Upstream: `cuda_sampler.zig:86`-`:88`.
#[must_use]
pub fn draw_launch_args(s: &Sampler) -> [Arg; 7] {
    s.append_draw_args()
}

/// The grammar mask launch args: `full`, `vocab`, `bits`, `words`.
///
/// Upstream: `cuda_sampler.zig:107`-`:113`.
#[must_use]
pub fn mask_args(full: u64, vocab: usize, bits: u64, words: usize) -> [Arg; 4] {
    [
        Arg {
            size: 8,
            value: full,
        },
        Arg {
            size: 4,
            value: vocab as u64,
        },
        Arg {
            size: 8,
            value: bits,
        },
        Arg {
            size: 4,
            value: words as u64,
        },
    ]
}

/// The grammar mask launch: one row a grid step, 256 threads.
///
/// Upstream: `cuda_sampler.zig:113`.
#[must_use]
pub fn mask_launch(rows: usize) -> Launch {
    Launch {
        grid_x: rows as u32,
        block_x: 256,
    }
}

/// The logprob rows launch args: `full`, `vocab`, `picks`, `k`, `1` (the rank
/// too), `out`.
///
/// Upstream: `cuda_sampler.zig:117`-`:125`.
#[must_use]
pub fn logprob_args(full: u64, vocab: usize, picks: u64, k: u8, out: u64) -> [Arg; 6] {
    [
        Arg {
            size: 8,
            value: full,
        },
        Arg {
            size: 4,
            value: vocab as u64,
        },
        Arg {
            size: 8,
            value: picks,
        },
        Arg {
            size: 4,
            value: u64::from(k),
        },
        Arg { size: 4, value: 1 },
        Arg {
            size: 8,
            value: out,
        },
    ]
}

/// The logprob rows launch: one row a grid step, 1024 threads.
///
/// Upstream: `cuda_sampler.zig:125`.
#[must_use]
pub fn logprob_launch(rows: usize) -> Launch {
    Launch {
        grid_x: rows as u32,
        block_x: 1024,
    }
}

/// One rank-local copy `gather` makes per row: destination and source device
/// addresses and bytes (`full + (row * V + span.lo) * 2`, `logits + row *
/// span.len() * 2`, `span.len() * 2`).
///
/// Upstream: `cuda_sampler.zig:94`-`:99`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyJob {
    pub dst: u64,
    pub src: u64,
    pub bytes: usize,
}

/// The copy jobs gathering `mine`'s rows into `full`, in rank order and row
/// order. `spans` holds each rank's vocabulary span `(lo, len)`.
///
/// Upstream: `cuda_sampler.zig:94  pub fn gather`.
///
/// # Panics
/// Panics when a local rank has no span in `spans`.
#[must_use]
pub fn gather_jobs(
    vocab: usize,
    full: u64,
    spans: &[(usize, usize)],
    mine: &[Local],
    rows: usize,
) -> Vec<CopyJob> {
    let mut jobs = Vec::with_capacity(mine.len() * rows);
    for l in mine {
        let (lo, len) = spans[l.rank];
        for row in 0..rows {
            jobs.push(CopyJob {
                dst: full + ((row * vocab + lo) as u64) * 2,
                src: l.logits + ((row * len) as u64) * 2,
                bytes: len * 2,
            });
        }
    }
    jobs
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_sampler.zig:138`: rules as nemotron's sampler fills them;
    /// temperature 0 is greedy.
    #[test]
    fn rules_as_nemotron_cuda_sampler_fills_them_temperature_zero_is_greedy() {
        let s = Sampling {
            seed: 1234,
            temperature: 0.5,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
        };
        let r = rule(check(Some(s)).expect("sampled"));
        assert_eq!(r.inv_t, 2.0);
        assert_eq!(r.top_k, 20);
        assert!(r.min_log.is_infinite());
        assert_eq!(core::mem::size_of::<Rule>(), 32);
        assert_eq!(
            check(Some(Sampling {
                seed: 0,
                temperature: 0.0,
                ..s
            })),
            None
        );
        assert_eq!(check(None), None);
    }

    /// Mirrors `cuda_sampler.zig:166`: MiniMax sampler PROB output is absent
    /// from storage and launch.
    ///
    /// Labelled adaptation: Rust has no `@hasField` reflection, so the
    /// four-buffer storage list and the seven-argument draw list pin the same
    /// absence of a probability output.
    #[test]
    fn minimax_sampler_prob_output_is_absent_from_storage_and_launch() {
        assert!(!Sampler::STORAGE_FIELDS.contains(&"prob"));
        assert_eq!(Sampler::STORAGE_FIELDS.len(), 4);
        let sampler = Sampler {
            full: 0x1000,
            rule: 0x2000,
            meta: 0x3000,
            tok: 0x4000,
            vocab: 17,
            rows: 1,
        };
        let args = sampler.append_draw_args();
        let expected = [0x1000u64, 17, 0x2000, 0x3000, 0, 0x4000, 0];
        assert_eq!(args.len(), expected.len());
        assert_eq!(args[6].size, 8);
        for (value, arg) in expected.iter().zip(args.iter()) {
            assert_eq!(arg.integer(), *value);
        }
        assert_eq!(
            args.iter().map(|a| a.size).collect::<Vec<_>>(),
            [8, 4, 8, 8, 4, 8, 8]
        );
    }

    /// Port-added: draw metadata, draw/mask/logprob geometry and gather copy
    /// addresses follow `cuda_sampler.zig:84`-`:125`.
    #[test]
    fn port_added_draw_geometry_and_gather_jobs_follow_the_launch_sizes() {
        assert_eq!(draw_meta(1), Some([0, 0, 0, 0]));
        assert_eq!(draw_meta(12), Some([11, 0, 0, 0]));
        assert_eq!(draw_meta(0), None);
        assert_eq!(
            draw_launch(3),
            Launch {
                grid_x: 3,
                block_x: 1024
            }
        );
        assert_eq!(
            mask_launch(5),
            Launch {
                grid_x: 5,
                block_x: 256
            }
        );
        assert_eq!(
            logprob_launch(2),
            Launch {
                grid_x: 2,
                block_x: 1024
            }
        );
        let m = mask_args(0x1000, 17, 0xdead_beef, 3);
        assert_eq!(
            m.iter().map(|a| (a.size, a.integer())).collect::<Vec<_>>(),
            [(8, 0x1000), (4, 17), (8, 0xdead_beef), (4, 3)]
        );
        let lp = logprob_args(0x1000, 17, 0x5000, 4, 0x6000);
        assert_eq!(
            lp.iter().map(|a| (a.size, a.integer())).collect::<Vec<_>>(),
            [
                (8, 0x1000),
                (4, 17),
                (8, 0x5000),
                (4, 4),
                (4, 1),
                (8, 0x6000)
            ]
        );
        let sampler = Sampler {
            full: 0x1000,
            rule: 0x2000,
            meta: 0x3000,
            tok: 0x4000,
            vocab: 17,
            rows: 3,
        };
        assert_eq!(sampler.full_bytes(), 3 * 17 * 2);
        assert_eq!(sampler.tok_bytes(), 12);
        assert_eq!(Sampler::RULE_BYTES, 32);
        assert_eq!(Sampler::META_BYTES, 16);
        // rank 1 has columns [5, 9): its three rows copy from its own 4-wide rows
        let jobs = gather_jobs(
            17,
            0x1000,
            &[(0, 5), (5, 4)],
            &[Local {
                rank: 1,
                logits: 0x8000,
            }],
            3,
        );
        assert_eq!(
            jobs,
            vec![
                CopyJob {
                    dst: 0x1000 + (5 * 2),
                    src: 0x8000,
                    bytes: 8
                },
                CopyJob {
                    dst: 0x1000 + ((17 + 5) * 2),
                    src: 0x8000 + 8,
                    bytes: 8
                },
                CopyJob {
                    dst: 0x1000 + ((34 + 5) * 2),
                    src: 0x8000 + 16,
                    bytes: 8
                },
            ]
        );
    }
}
