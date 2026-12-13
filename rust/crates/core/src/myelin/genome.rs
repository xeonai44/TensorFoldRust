//! Myelin schedule genome: canonical DNA, validation, candidate generation,
//! and disk serialization.
//!
//! Port of `zig/src/core/myelin/genome.zig` (580 lines). Zig's `extern`-free
//! structs map directly; the `anytype` writer becomes `std::fmt::Write`, and
//! the genome equality is the derived `PartialEq`.

use sha2::{Digest, Sha256};

/// Which pass a shape serves.
///
/// Upstream: `genome.zig:5  pub const Phase`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Phase {
    #[default]
    Decode = 0,
    Prefill = 1,
}

/// A projection shape and serving context that Myelin optimizes
/// independently.
///
/// Upstream: `genome.zig:8  pub const ShapeKey`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShapeKey {
    pub n: u32,
    pub k: u32,
    pub bits: u8,
    pub group: u16,
    pub sk: u8,
    pub skip: u32,
    pub cut: [u32; 2],
    pub output_f32: bool,
    pub phase: Phase,
    pub external_sums: bool,
}

impl Default for ShapeKey {
    fn default() -> ShapeKey {
        ShapeKey {
            n: 0,
            k: 0,
            bits: 4,
            group: 64,
            sk: 1,
            skip: 0,
            cut: [0, 0],
            output_f32: false,
            phase: Phase::Decode,
            external_sums: true,
        }
    }
}

impl ShapeKey {
    /// The tiles a row pass takes.
    ///
    /// Upstream: `genome.zig:20  pub fn tileCount`.
    pub fn tile_count(&self) -> usize {
        if self.skip == 0 {
            return (self.n as usize).div_ceil(32);
        }
        let half = self.n as usize / 64;
        2 * half.saturating_sub(self.skip as usize)
    }

    /// The quantization groups a row holds.
    ///
    /// Upstream: `genome.zig:26  pub fn groupCount`.
    pub fn group_count(&self) -> usize {
        if self.cut[1] > 0 {
            self.cut[1] as usize
        } else {
            self.k as usize / self.group as usize
        }
    }

    /// Bytes read for weights and scale/bias metadata per call (for roofline
    /// math).
    ///
    /// Upstream: `genome.zig:31  pub fn weightBytes`.
    pub fn weight_bytes(&self) -> u64 {
        let tiles = self.tile_count() as u64;
        let cols = u64::from(self.n).min(tiles * 32);
        let groups = self.group_count() as u64;
        let elems = cols * groups * u64::from(self.group);
        elems * u64::from(self.bits) / 8 + cols * groups * 4
    }

    /// The one-line shape label the profiler prints.
    ///
    /// Upstream: `genome.zig:39  pub fn formatLabel` (the caller's buffer is
    /// an owned string here).
    pub fn format_label(&self) -> String {
        format!(
            "{} {}x{} q{}g{} sk{}{}",
            if self.phase == Phase::Prefill {
                "prefill"
            } else {
                "decode"
            },
            self.n,
            self.k,
            self.bits,
            self.group,
            self.sk,
            if self.external_sums { "" } else { " noxs" },
        )
    }
}

/// Evolvable Metal schedule parameters for `tf_lane_reg`; defaults equal the
/// static baseline byte for byte.
///
/// Upstream: `genome.zig:53  pub const Genome`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Genome {
    pub rm: u8,
    pub sg_m: u8,
    pub tn: u8,
    pub pf: u8,
    pub unroll: u8,
    pub swizzle: u8,
    pub inline_sums: bool,
    pub max_tg: bool,
    pub long_dispatch: bool,
    pub compact_m1: bool,
    pub sk_override: u8,
}

impl Default for Genome {
    fn default() -> Genome {
        Genome {
            rm: 1,
            sg_m: 1,
            tn: 1,
            pf: 1,
            unroll: 0,
            swizzle: 1,
            inline_sums: false,
            max_tg: false,
            long_dispatch: false,
            compact_m1: false,
            sk_override: 0,
        }
    }
}

impl Genome {
    /// The static baseline, with the long-prompt dispatch when asked.
    ///
    /// Upstream: `genome.zig:66  pub fn baseline`.
    pub fn baseline(long_prompt: bool) -> Genome {
        Genome {
            long_dispatch: long_prompt,
            ..Genome::default()
        }
    }

    /// Packs all 11 genes losslessly into a non-zero u32 fingerprint for
    /// O(1) visited-set dedup.
    ///
    /// Upstream: `genome.zig:75  pub fn pack`.
    pub fn pack(&self) -> u32 {
        let rm_b: u32 = if self.rm == 4 {
            2
        } else if self.rm == 2 {
            1
        } else {
            0
        };
        let sg_b: u32 = if self.sg_m == 4 {
            2
        } else if self.sg_m == 2 {
            1
        } else {
            0
        };
        let tn_b: u32 = if self.tn == 4 {
            2
        } else if self.tn == 2 {
            1
        } else {
            0
        };
        let pf_b: u32 = u32::from(self.pf.min(2));
        let ur_b: u32 = if self.unroll == 4 {
            2
        } else if self.unroll == 2 {
            1
        } else {
            0
        };
        let sw_b: u32 = if self.swizzle == 8 {
            3
        } else if self.swizzle == 4 {
            2
        } else if self.swizzle == 2 {
            1
        } else {
            0
        };
        let sk_b: u32 = match self.sk_override {
            1 => 1,
            2 => 2,
            4 => 3,
            8 => 4,
            _ => 0,
        };
        0x8000_0000
            | rm_b
            | (sg_b << 2)
            | (tn_b << 4)
            | (pf_b << 6)
            | (ur_b << 8)
            | (sw_b << 10)
            | (u32::from(self.inline_sums) << 12)
            | (u32::from(self.max_tg) << 13)
            | (u32::from(self.long_dispatch) << 14)
            | (u32::from(self.compact_m1) << 15)
            | (sk_b << 16)
    }

    /// The split-K a schedule runs with: its override, else the shape's.
    ///
    /// Upstream: `genome.zig:97  pub fn effectiveSk`.
    pub fn effective_sk(&self, key: &ShapeKey) -> u8 {
        if self.sk_override > 0 {
            self.sk_override
        } else {
            key.sk
        }
    }

    /// The serial rm for an install's `row_mult` (= rm * sg_m, rowBlocks);
    /// None unless rm is 1, 2 or 4.
    ///
    /// Upstream: `genome.zig:102  pub fn rmFor`.
    pub fn rm_for(row_mult: u8, sg_m: u8) -> Option<u8> {
        if sg_m == 0 || row_mult % sg_m != 0 {
            return None;
        }
        let rm = row_mult / sg_m;
        if matches!(rm, 1 | 2 | 4) {
            Some(rm)
        } else {
            None
        }
    }

    /// Total 16-row blocks processed per threadgroup (serial rm *
    /// cooperative sg_m).
    ///
    /// Upstream: `genome.zig:109  pub fn rowBlocks`.
    pub fn row_blocks(&self) -> u8 {
        self.rm * self.sg_m
    }

    /// Strict bit-identity holds whenever split-K is unchanged from the
    /// baseline kernel.
    ///
    /// Upstream: `genome.zig:114  pub fn bitExact`.
    pub fn bit_exact(&self, key: &ShapeKey) -> bool {
        self.sk_override == 0 || self.sk_override == key.sk
    }

    /// Whether the genome is a legal schedule for this shape.
    ///
    /// Upstream: `genome.zig:118  pub fn isValid`.
    pub fn is_valid(&self, key: &ShapeKey, allow_sk: bool) -> bool {
        if key.bits != 4 && key.bits != 8 {
            return false;
        }
        if key.group != 64 || key.n == 0 || key.n % 32 != 0 {
            return false;
        }
        if !matches!(self.rm, 1 | 2 | 4) {
            return false;
        }
        if !matches!(self.sg_m, 1 | 2 | 4) {
            return false;
        }
        if !matches!(self.tn, 1 | 2 | 4) {
            return false;
        }
        if self.rm > 1 && self.sg_m > 1 {
            return false;
        }
        if self.sg_m > 1
            && self.tn > 1
            && !(self.tn == 2 && key.phase == Phase::Prefill && self.pf <= 1)
        {
            return false;
        }
        if self.rm > 1
            && self.tn > 1
            && !(self.rm == 2 && self.tn == 2 && key.phase == Phase::Prefill && self.pf <= 1)
        {
            return false;
        }
        if self.tn == 4
            && !(self.rm == 1
                && self.sg_m == 1
                && ((self.compact_m1 && self.pf == 0) || (!self.compact_m1 && self.pf <= 1)))
        {
            return false;
        }
        if self.pf > 2 {
            return false;
        }
        if self.unroll != 0 && self.unroll != 2 && self.unroll != 4 {
            return false;
        }
        if !matches!(self.swizzle, 1 | 2 | 4 | 8) {
            return false;
        }
        if self.tn > 1 && key.tile_count() < self.tn as usize {
            return false;
        }
        if self.sk_override != 0 && !allow_sk {
            return false;
        }
        let sk = self.effective_sk(key);
        if !matches!(sk, 1 | 2 | 4 | 8) {
            return false;
        }
        if u32::from(sk) * u32::from(self.sg_m) * 32 > 1024 {
            return false;
        }
        let gn = key.group_count();
        if gn < sk as usize {
            return false;
        }
        if self.sg_m > 1 {
            // w_shared[2] at any tn.
            let w_tg = sk as usize * 32 * (if key.bits == 8 { 96 } else { 64 }) * 2;
            let part_tg = sk.saturating_sub(1).max(1) as usize * self.sg_m as usize * 16 * 32 * 4;
            if w_tg + part_tg > 30000 {
                return false;
            }
        }
        if self.compact_m1 && (self.rm != 1 || self.sg_m != 1 || key.phase != Phase::Decode) {
            return false;
        }
        if self.inline_sums {
            if self.rm != 1 || self.sg_m != 1 || key.external_sums || key.phase == Phase::Prefill {
                return false;
            }
            let gps = gn.div_ceil(sk as usize);
            let xs_rows: usize = if self.compact_m1 { 1 } else { 16 };
            let xs_bytes = sk as usize * gps * xs_rows * 4;
            let part_bytes = sk.saturating_sub(1).max(1) as usize * xs_rows * 32 * 4;
            if xs_bytes + part_bytes > 30000 {
                return false;
            }
        }
        !(key.phase == Phase::Decode
            && (self.rm > 1 || self.sg_m > 1 || self.swizzle > 1 || self.long_dispatch))
    }

    /// The canonical DNA string.
    ///
    /// Upstream: `genome.zig:158  pub fn formatDna` (the caller's buffer is an
    /// owned string here).
    pub fn format_dna(&self) -> String {
        let mut out = if self.sg_m > 1 && self.tn > 1 {
            format!("SGM{}·TN{}·PF{}", self.sg_m, self.tn, self.pf)
        } else if self.sg_m > 1 {
            format!("SGM{}·PF{}", self.sg_m, self.pf)
        } else {
            format!("RM{}·TN{}·PF{}", self.rm, self.tn, self.pf)
        };
        if self.unroll > 1 {
            out.push_str(&format!("·U{}", self.unroll));
        }
        if self.swizzle > 1 {
            out.push_str(&format!("·SWZ{}", self.swizzle));
        }
        if self.inline_sums {
            out.push_str("·IXS");
        }
        if self.compact_m1 {
            out.push_str("·M1");
        }
        if self.max_tg {
            out.push_str("·MTG");
        }
        if self.long_dispatch {
            out.push_str("·LONG");
        }
        if self.sk_override > 0 {
            out.push_str(&format!("·SK{}", self.sk_override));
        }
        out
    }
}

/// Adds `cand` when it is new, valid and not the skipped genome.
///
/// Upstream: `genome.zig:384  fn pushUnique`.
fn push_unique(
    out: &mut [Genome],
    count: usize,
    cand: Genome,
    skip: Genome,
    key: &ShapeKey,
    allow_sk: bool,
) -> usize {
    if count >= out.len() {
        return count;
    }
    if cand == skip || !cand.is_valid(key, allow_sk) {
        return count;
    }
    for existing in &out[..count] {
        if *existing == cand {
            return count;
        }
    }
    out[count] = cand;
    count + 1
}

impl Genome {
    /// Generates row-width-aware stage-1 candidates for a shape, excluding
    /// the incumbent.
    ///
    /// Upstream: `genome.zig:178  pub fn stage1Candidates`.
    pub fn stage1_candidates(
        key: &ShapeKey,
        base: Genome,
        last_rows: u32,
        allow_sk: bool,
        out: &mut [Genome],
    ) -> usize {
        let mut n: usize = 0;
        if key.phase == Phase::Prefill {
            for c in [
                Genome { pf: 0, ..base },
                Genome {
                    pf: 0,
                    swizzle: 2,
                    ..base
                },
                Genome {
                    pf: 0,
                    swizzle: 4,
                    ..base
                },
                Genome {
                    pf: 0,
                    max_tg: true,
                    ..base
                },
                Genome { swizzle: 2, ..base },
                Genome { swizzle: 4, ..base },
                Genome {
                    max_tg: true,
                    ..base
                },
                Genome { pf: 2, ..base },
                Genome {
                    tn: 2,
                    pf: 0,
                    ..base
                },
                Genome { tn: 2, ..base },
                Genome {
                    tn: 2,
                    max_tg: true,
                    ..base
                },
                Genome {
                    sg_m: 2,
                    tn: 2,
                    ..base
                },
                Genome {
                    sg_m: 4,
                    tn: 2,
                    ..base
                },
                Genome {
                    rm: 2,
                    tn: 2,
                    ..base
                },
                Genome {
                    tn: 4,
                    pf: 0,
                    ..base
                },
                Genome { rm: 2, ..base },
                Genome { rm: 4, ..base },
                Genome { sg_m: 2, ..base },
                Genome { sg_m: 4, ..base },
            ] {
                n = push_unique(out, n, c, base, key, allow_sk);
            }
            if allow_sk {
                for sk in [1u8, 2, 4] {
                    n = push_unique(
                        out,
                        n,
                        Genome {
                            sk_override: sk,
                            ..base
                        },
                        base,
                        key,
                        allow_sk,
                    );
                }
            }
        } else if last_rows <= 1 {
            if !key.external_sums {
                n = push_unique(
                    out,
                    n,
                    Genome {
                        tn: 4,
                        inline_sums: true,
                        compact_m1: true,
                        pf: 0,
                        ..base
                    },
                    base,
                    key,
                    allow_sk,
                );
                n = push_unique(
                    out,
                    n,
                    Genome {
                        tn: 2,
                        inline_sums: true,
                        compact_m1: true,
                        ..base
                    },
                    base,
                    key,
                    allow_sk,
                );
                n = push_unique(
                    out,
                    n,
                    Genome {
                        inline_sums: true,
                        compact_m1: true,
                        ..base
                    },
                    base,
                    key,
                    allow_sk,
                );
                n = push_unique(
                    out,
                    n,
                    Genome {
                        inline_sums: true,
                        compact_m1: true,
                        pf: 0,
                        ..base
                    },
                    base,
                    key,
                    allow_sk,
                );
            }
            for c in [
                Genome {
                    tn: 4,
                    compact_m1: true,
                    pf: 0,
                    ..base
                },
                Genome {
                    tn: 4,
                    compact_m1: true,
                    pf: 0,
                    max_tg: true,
                    ..base
                },
                Genome {
                    tn: 2,
                    compact_m1: true,
                    ..base
                },
                Genome {
                    tn: 2,
                    compact_m1: true,
                    pf: 0,
                    ..base
                },
                Genome {
                    tn: 2,
                    compact_m1: true,
                    max_tg: true,
                    ..base
                },
                Genome {
                    compact_m1: true,
                    ..base
                },
                Genome {
                    compact_m1: true,
                    pf: 0,
                    ..base
                },
                Genome {
                    compact_m1: true,
                    max_tg: true,
                    ..base
                },
                Genome {
                    compact_m1: true,
                    pf: 0,
                    max_tg: true,
                    ..base
                },
                Genome { tn: 2, ..base },
                Genome { pf: 0, ..base },
                Genome {
                    max_tg: true,
                    ..base
                },
            ] {
                n = push_unique(out, n, c, base, key, allow_sk);
            }
            if allow_sk {
                for sk in [1u8, 2, 4, 8] {
                    n = push_unique(
                        out,
                        n,
                        Genome {
                            sk_override: sk,
                            compact_m1: true,
                            ..base
                        },
                        base,
                        key,
                        allow_sk,
                    );
                    n = push_unique(
                        out,
                        n,
                        Genome {
                            sk_override: sk,
                            tn: 2,
                            compact_m1: true,
                            ..base
                        },
                        base,
                        key,
                        allow_sk,
                    );
                }
            }
        } else {
            if !key.external_sums {
                n = push_unique(
                    out,
                    n,
                    Genome {
                        tn: 2,
                        inline_sums: true,
                        ..base
                    },
                    base,
                    key,
                    allow_sk,
                );
                n = push_unique(
                    out,
                    n,
                    Genome {
                        inline_sums: true,
                        ..base
                    },
                    base,
                    key,
                    allow_sk,
                );
                n = push_unique(
                    out,
                    n,
                    Genome {
                        inline_sums: true,
                        pf: 0,
                        ..base
                    },
                    base,
                    key,
                    allow_sk,
                );
            }
            for c in [
                Genome { tn: 4, ..base },
                Genome {
                    tn: 4,
                    pf: 0,
                    ..base
                },
                Genome {
                    tn: 4,
                    max_tg: true,
                    ..base
                },
                Genome { tn: 2, ..base },
                Genome {
                    tn: 2,
                    pf: 0,
                    ..base
                },
                Genome {
                    tn: 2,
                    pf: 2,
                    ..base
                },
                Genome {
                    tn: 2,
                    max_tg: true,
                    ..base
                },
                Genome {
                    tn: 2,
                    unroll: 2,
                    ..base
                },
                Genome { pf: 0, ..base },
                Genome { pf: 2, ..base },
                Genome {
                    max_tg: true,
                    ..base
                },
                Genome { unroll: 2, ..base },
                Genome { unroll: 4, ..base },
            ] {
                n = push_unique(out, n, c, base, key, allow_sk);
            }
            if allow_sk {
                for sk in [1u8, 2, 4, 8] {
                    n = push_unique(
                        out,
                        n,
                        Genome {
                            sk_override: sk,
                            tn: 2,
                            ..base
                        },
                        base,
                        key,
                        allow_sk,
                    );
                    n = push_unique(
                        out,
                        n,
                        Genome {
                            sk_override: sk,
                            ..base
                        },
                        base,
                        key,
                        allow_sk,
                    );
                }
            }
        }
        n
    }

    /// Breeds novel schedules by crossing structural tiling genes with
    /// scheduling genes from two winners.
    ///
    /// Upstream: `genome.zig:266  pub fn crossoverBreed`.
    pub fn crossover_breed(
        key: &ShapeKey,
        a: Genome,
        b: Genome,
        allow_sk: bool,
        out: &mut [Genome],
    ) -> usize {
        let mut n: usize = 0;
        if a == b {
            return 0;
        }
        let c1 = Genome {
            rm: a.rm,
            sg_m: a.sg_m,
            tn: a.tn,
            compact_m1: a.compact_m1,
            inline_sums: a.inline_sums,
            pf: b.pf,
            unroll: b.unroll,
            swizzle: b.swizzle,
            max_tg: b.max_tg,
            long_dispatch: b.long_dispatch,
            sk_override: a.sk_override,
        };
        let c2 = Genome {
            rm: b.rm,
            sg_m: b.sg_m,
            tn: b.tn,
            compact_m1: b.compact_m1,
            inline_sums: b.inline_sums,
            pf: a.pf,
            unroll: a.unroll,
            swizzle: a.swizzle,
            max_tg: a.max_tg,
            long_dispatch: a.long_dispatch,
            sk_override: b.sk_override,
        };
        let c3 = Genome {
            rm: a.rm,
            sg_m: a.sg_m,
            tn: a.tn,
            compact_m1: a.compact_m1 || b.compact_m1,
            inline_sums: a.inline_sums || b.inline_sums,
            pf: b.pf,
            unroll: if a.unroll > 1 { a.unroll } else { b.unroll },
            swizzle: a.swizzle.max(b.swizzle),
            max_tg: a.max_tg || b.max_tg,
            long_dispatch: a.long_dispatch || b.long_dispatch,
            sk_override: if a.sk_override > 0 {
                a.sk_override
            } else {
                b.sk_override
            },
        };
        for cand in [c1, c2, c3] {
            if cand != a && cand != b {
                n = push_unique(out, n, cand, a, key, allow_sk);
            }
        }
        n
    }

    /// Generates stage-2 crossover children and local mutations around the
    /// current winning genome.
    ///
    /// Upstream: `genome.zig:315  pub fn stage2Mutations`.
    pub fn stage2_mutations(
        key: &ShapeKey,
        best: Genome,
        runner_up: Option<Genome>,
        last_rows: u32,
        allow_sk: bool,
        out: &mut [Genome],
    ) -> usize {
        let mut n: usize = 0;
        if let Some(ru) = runner_up {
            n += Genome::crossover_breed(key, best, ru, allow_sk, &mut out[n..]);
        }
        for pf in [0u8, 1, 2] {
            n = push_unique(out, n, Genome { pf, ..best }, best, key, allow_sk);
        }
        for unroll in [0u8, 2, 4] {
            n = push_unique(out, n, Genome { unroll, ..best }, best, key, allow_sk);
        }
        for max_tg in [false, true] {
            n = push_unique(out, n, Genome { max_tg, ..best }, best, key, allow_sk);
        }
        if best.rm == 1 && best.sg_m == 1 {
            let tn = if best.tn == 2 { 1 } else { 2 };
            n = push_unique(out, n, Genome { tn, ..best }, best, key, allow_sk);
        }
        if key.phase == Phase::Prefill {
            for swizzle in [1u8, 2, 4, 8] {
                n = push_unique(out, n, Genome { swizzle, ..best }, best, key, allow_sk);
            }
        } else {
            if last_rows <= 1 {
                n = push_unique(
                    out,
                    n,
                    Genome {
                        compact_m1: !best.compact_m1,
                        ..best
                    },
                    best,
                    key,
                    allow_sk,
                );
            }
            if !key.external_sums {
                n = push_unique(
                    out,
                    n,
                    Genome {
                        inline_sums: !best.inline_sums,
                        ..best
                    },
                    best,
                    key,
                    allow_sk,
                );
            }
        }
        n
    }
}

/// Serialized record saved to disk in the persistent evolved kernel cache.
///
/// Upstream: `genome.zig:399  pub const CacheEntry`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CacheEntry {
    pub key: ShapeKey,
    pub genome: Genome,
    pub baseline_us: f64,
    pub evolved_us: f64,
    pub gain_pct: f64,
    pub bit_exact: bool,
}

/// Writes one cache line.
///
/// Upstream: `genome.zig:408  pub fn writeCacheLine`.
///
/// # Errors
/// The writer's.
pub fn write_cache_line(out: &mut impl std::fmt::Write, entry: &CacheEntry) -> std::fmt::Result {
    let k = &entry.key;
    let g = &entry.genome;
    writeln!(
        out,
        "v3 {} {} {} {} {} {} {} {} {} {} {} | {} {} {} {} {} {} {} {} {} {} {} | {:.3} {:.3} {:.2} {}",
        k.n,
        k.k,
        k.bits,
        k.group,
        k.sk,
        k.skip,
        k.cut[0],
        k.cut[1],
        u8::from(k.output_f32),
        k.phase as u8,
        u8::from(k.external_sums),
        g.rm,
        g.sg_m,
        g.tn,
        g.pf,
        g.unroll,
        g.swizzle,
        u8::from(g.inline_sums),
        u8::from(g.max_tg),
        u8::from(g.long_dispatch),
        u8::from(g.compact_m1),
        g.sk_override,
        entry.baseline_us,
        entry.evolved_us,
        entry.gain_pct,
        u8::from(entry.bit_exact),
    )
}

fn parse_int<T: std::str::FromStr>(tok: Option<&str>) -> Option<T> {
    tok?.parse().ok()
}

fn parse_float(tok: Option<&str>) -> Option<f64> {
    tok?.parse().ok()
}

/// Reads one cache line.
///
/// Upstream: `genome.zig:442  pub fn parseCacheLine`.
pub fn parse_cache_line(line: &str) -> Option<CacheEntry> {
    let trimmed = line.trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n'));
    let rest = trimmed.strip_prefix("v3 ")?;
    let mut it = rest.split([' ', '|']).filter(|s| !s.is_empty());
    let n = parse_int::<u32>(it.next())?;
    let k = parse_int::<u32>(it.next())?;
    let bits = parse_int::<u8>(it.next())?;
    let group = parse_int::<u16>(it.next())?;
    let sk = parse_int::<u8>(it.next())?;
    let skip = parse_int::<u32>(it.next())?;
    let c0 = parse_int::<u32>(it.next())?;
    let c1 = parse_int::<u32>(it.next())?;
    let f32_out = parse_int::<u8>(it.next())? != 0;
    let phase = match parse_int::<u8>(it.next())? {
        1 => Phase::Prefill,
        0 => Phase::Decode,
        _ => return None,
    };
    let ext = parse_int::<u8>(it.next())? != 0;
    let rm = parse_int::<u8>(it.next())?;
    let sg_m = parse_int::<u8>(it.next())?;
    let tn = parse_int::<u8>(it.next())?;
    let pf = parse_int::<u8>(it.next())?;
    let unroll = parse_int::<u8>(it.next())?;
    let swizzle = parse_int::<u8>(it.next())?;
    let inline_sums = parse_int::<u8>(it.next())? != 0;
    let max_tg = parse_int::<u8>(it.next())? != 0;
    let long_dispatch = parse_int::<u8>(it.next())? != 0;
    let compact_m1 = parse_int::<u8>(it.next())? != 0;
    let sk_override = parse_int::<u8>(it.next())?;
    let baseline_us = parse_float(it.next())?;
    let evolved_us = parse_float(it.next())?;
    let gain_pct = parse_float(it.next())?;
    let bit_exact = parse_int::<u8>(it.next())? != 0;
    Some(CacheEntry {
        key: ShapeKey {
            n,
            k,
            bits,
            group,
            sk,
            skip,
            cut: [c0, c1],
            output_f32: f32_out,
            phase,
            external_sums: ext,
        },
        genome: Genome {
            rm,
            sg_m,
            tn,
            pf,
            unroll,
            swizzle,
            inline_sums,
            max_tg,
            long_dispatch,
            compact_m1,
            sk_override,
        },
        baseline_us,
        evolved_us,
        gain_pct,
        bit_exact,
    })
}

/// One evolved-kernel policy decision.
///
/// Upstream: `genome.zig:491  pub const PolicyCache`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolicyCache {
    pub commit_every: u32,
    pub gain_pct: f64,
}

/// Writes one policy line.
///
/// Upstream: `genome.zig:496  pub fn writePolicyLine`.
///
/// # Errors
/// The writer's.
pub fn write_policy_line(out: &mut impl std::fmt::Write, p: &PolicyCache) -> std::fmt::Result {
    writeln!(out, "p1 {} {:.2}", p.commit_every, p.gain_pct)
}

/// Reads one policy line.
///
/// Upstream: `genome.zig:500  pub fn parsePolicyLine`.
pub fn parse_policy_line(line: &str) -> Option<PolicyCache> {
    let trimmed = line.trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n'));
    let rest = trimmed.strip_prefix("p1 ")?;
    let mut it = rest.split(' ');
    let commit_every = parse_int::<u32>(it.next())?;
    let gain_pct = parse_float(it.next())?;
    if !matches!(commit_every, 0 | 4 | 8 | 16 | 32) {
        return None;
    }
    Some(PolicyCache {
        commit_every,
        gain_pct,
    })
}

/// The cache identity: SHA-256 of the format line, device, model dir and
/// split-K flag, as the first eight digest bytes in hex.
///
/// Upstream: `genome.zig:510  pub fn cacheIdentityHash` (the caller's
/// allocator is gone: the hex string is owned).
pub fn cache_identity_hash(device: &str, model_dir: &str, allow_sk: bool) -> String {
    let mut h = Sha256::new();
    h.update(b"tensorfold-myelin-v3\n");
    h.update(device.as_bytes());
    h.update(b"\n");
    h.update(model_dir.as_bytes());
    h.update(if allow_sk { b"\nsk=1\n" } else { b"\nsk=0\n" });
    let digest = h.finalize();
    let mut out = String::new();
    for b in &digest[..8] {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `genome.zig:523  test "myelin genome: validation, candidate
    /// generation, and cache round-trip"`.
    #[test]
    fn validation_candidate_generation_and_cache_round_trip() {
        let prefill_key = ShapeKey {
            n: 34816,
            k: 5120,
            bits: 4,
            group: 64,
            sk: 1,
            phase: Phase::Prefill,
            external_sums: true,
            ..ShapeKey::default()
        };
        let decode_key = ShapeKey {
            n: 5120,
            k: 6144,
            bits: 4,
            group: 64,
            sk: 4,
            phase: Phase::Decode,
            external_sums: false,
            ..ShapeKey::default()
        };
        assert!(
            Genome {
                rm: 4,
                swizzle: 4,
                long_dispatch: true,
                ..Genome::default()
            }
            .is_valid(&prefill_key, false)
        );
        assert!(
            !Genome {
                rm: 4,
                tn: 2,
                ..Genome::default()
            }
            .is_valid(&prefill_key, false)
        );
        assert!(
            !Genome {
                rm: 4,
                ..Genome::default()
            }
            .is_valid(&decode_key, false)
        );
        assert!(
            Genome {
                inline_sums: true,
                max_tg: true,
                ..Genome::default()
            }
            .is_valid(&decode_key, false)
        );
        assert!(
            !Genome {
                sk_override: 2,
                ..Genome::default()
            }
            .is_valid(&decode_key, false)
        );
        assert!(
            Genome {
                sk_override: 2,
                ..Genome::default()
            }
            .is_valid(&decode_key, true)
        );

        let mut cands = [Genome::default(); 32];
        let np = Genome::stage1_candidates(
            &prefill_key,
            Genome::baseline(false),
            512,
            false,
            &mut cands,
        );
        assert!(np >= 8);
        for c in &cands[..np] {
            assert!(c.bit_exact(&prefill_key));
        }

        let nd =
            Genome::stage1_candidates(&decode_key, Genome::baseline(false), 1, false, &mut cands);
        assert!(nd >= 6);
        assert!(cands[0].inline_sums);

        let nb =
            Genome::stage1_candidates(&decode_key, Genome::baseline(false), 16, false, &mut cands);
        assert!(nb >= 6);
        for c in &cands[..nb] {
            assert!(!c.compact_m1);
        }

        let mut bred = [Genome::default(); 8];
        let n_bred = Genome::crossover_breed(
            &decode_key,
            Genome {
                tn: 2,
                compact_m1: true,
                ..Genome::default()
            },
            Genome {
                pf: 0,
                max_tg: true,
                unroll: 4,
                ..Genome::default()
            },
            false,
            &mut bred,
        );
        assert!(n_bred >= 2);

        let mut out = String::new();
        let orig = CacheEntry {
            key: prefill_key,
            genome: Genome {
                rm: 4,
                pf: 2,
                unroll: 2,
                swizzle: 4,
                max_tg: true,
                long_dispatch: true,
                ..Genome::default()
            },
            baseline_us: 900.5,
            evolved_us: 310.25,
            gain_pct: 65.55,
            bit_exact: true,
        };
        write_cache_line(&mut out, &orig).expect("a line");
        let parsed = parse_cache_line(&out).expect("a parse");
        assert_eq!(orig.key, parsed.key);
        assert_eq!(orig.genome, parsed.genome);
        assert!(parsed.bit_exact);
    }

    /// Upstream: `genome.zig:560  test "myelin genome: a two-simdgroup
    /// schedule is admitted only where both its shared weight buffers fit a
    /// threadgroup"`.
    #[test]
    fn a_two_simdgroup_schedule_is_admitted_only_where_both_buffers_fit() {
        let q8 = ShapeKey {
            n: 10240,
            k: 5120,
            bits: 8,
            group: 64,
            sk: 4,
            phase: Phase::Prefill,
            external_sums: true,
            ..ShapeKey::default()
        };
        let q4 = ShapeKey { bits: 4, ..q8 };
        let q8_sk2 = ShapeKey { sk: 2, ..q8 };
        // 8-bit at K split 4: 2 * 4 * 32 * 96 shared bytes and 12,288 of
        // partials is the 36,864 Metal refuses to build.
        assert!(
            !Genome {
                sg_m: 2,
                pf: 0,
                ..Genome::default()
            }
            .is_valid(&q8, false)
        );
        assert!(
            Genome {
                sg_m: 2,
                pf: 0,
                ..Genome::default()
            }
            .is_valid(&q8_sk2, false)
        );
        assert!(
            Genome {
                sg_m: 2,
                pf: 0,
                ..Genome::default()
            }
            .is_valid(&q4, false)
        );
        assert!(
            Genome {
                rm: 2,
                pf: 0,
                ..Genome::default()
            }
            .is_valid(&q8, false)
        );
    }

    /// Upstream: `genome.zig:573  test "myelin genome: an install's row_mult
    /// maps to the rm that gives it back"`.
    #[test]
    fn an_installs_row_mult_maps_to_the_rm_that_gives_it_back() {
        for (row_mult, sg_m) in [
            (1u8, 1u8),
            (2, 1),
            (4, 1),
            (2, 2),
            (4, 2),
            (8, 2),
            (4, 4),
            (8, 4),
            (16, 4),
        ] {
            let rm = Genome::rm_for(row_mult, sg_m).expect("a row_mult");
            assert_eq!(
                row_mult,
                Genome {
                    rm,
                    sg_m,
                    ..Genome::default()
                }
                .row_blocks()
            );
        }
        for (row_mult, sg_m) in [(0u8, 1u8), (3, 1), (8, 1), (1, 2), (6, 2), (2, 0)] {
            assert_eq!(Genome::rm_for(row_mult, sg_m), None);
        }
    }
}
