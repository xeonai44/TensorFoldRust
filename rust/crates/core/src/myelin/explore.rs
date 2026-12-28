//! Continuous evolutionary foraging: zero-duplicate visited memory, multi-gene
//! leaps, and space exhaustion proof.
//!
//! Port of `zig/src/core/myelin/explore.zig` (323 lines) and its upstream
//! exhaustion test. Fully host-portable: no Metal dependencies.

use super::genome::{Genome, Phase, ShapeKey};
use super::policy::{HallEntry, JobOrigin};

/// `explore.zig:6  pub const visited_cap`.
pub const VISITED_CAP: usize = 512;
/// `explore.zig:7  pub const visited_mask`.
pub const VISITED_MASK: usize = VISITED_CAP - 1;
/// `explore.zig:8  pub const max_explored_per_shape`.
pub const MAX_EXPLORED_PER_SHAPE: u16 = 384;

/// Fixed-size zero-allocation hash table of packed u32 genome fingerprints
/// (never retries a dead-end genome) (`explore.zig:11  pub const VisitedSet`).
#[derive(Clone, Debug)]
pub struct VisitedSet {
    pub slots: [u32; VISITED_CAP],
    pub count: u16,
}

impl Default for VisitedSet {
    fn default() -> VisitedSet {
        VisitedSet {
            slots: [0; VISITED_CAP],
            count: 0,
        }
    }
}

impl VisitedSet {
    /// `explore.zig:15  pub fn reset`.
    pub fn reset(&mut self) {
        self.slots = [0; VISITED_CAP];
        self.count = 0;
    }

    /// `explore.zig:20  pub fn contains`.
    #[must_use]
    pub fn contains(&self, g: Genome) -> bool {
        let key = g.pack();
        let mut idx = hash_slot(key);
        for _ in 0..VISITED_CAP {
            let cur = self.slots[idx];
            if cur == 0 {
                return false;
            }
            if cur == key {
                return true;
            }
            idx = (idx + 1) & VISITED_MASK;
        }
        false
    }

    /// `explore.zig:31  pub fn insert`.
    pub fn insert(&mut self, g: Genome) -> bool {
        if self.count >= MAX_EXPLORED_PER_SHAPE {
            return false;
        }
        let key = g.pack();
        let mut idx = hash_slot(key);
        for _ in 0..VISITED_CAP {
            let cur = self.slots[idx];
            if cur == key {
                return false;
            }
            if cur == 0 {
                self.slots[idx] = key;
                self.count += 1;
                return true;
            }
            idx = (idx + 1) & VISITED_MASK;
        }
        false
    }
}

fn hash_slot(key: u32) -> usize {
    let mixed = (key ^ (key >> 16)).wrapping_mul(0x45d9f3b);
    ((mixed ^ (mixed >> 16)) as usize) & VISITED_MASK
}

/// `explore.zig:51  pub const ForageProposal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForageProposal {
    pub genome: Genome,
    pub origin: JobOrigin,
    pub donor_id: u32,
}

impl ForageProposal {
    /// `explore.zig:51  pub const ForageProposal` (default `donor_id = 0`).
    #[must_use]
    pub fn new(genome: Genome, origin: JobOrigin) -> ForageProposal {
        ForageProposal {
            genome,
            origin,
            donor_id: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TileMode {
    rm: u8,
    sg_m: u8,
    tn: u8,
    compact_m1: bool,
}

const TILE_NONE: TileMode = TileMode {
    rm: 1,
    sg_m: 1,
    tn: 1,
    compact_m1: false,
};

const PREFILL_TILES: [TileMode; 10] = [
    TileMode { rm: 1, tn: 1, ..TILE_NONE },
    TileMode { rm: 1, tn: 2, ..TILE_NONE },
    TileMode { rm: 1, tn: 4, ..TILE_NONE },
    TileMode { rm: 2, tn: 1, ..TILE_NONE },
    TileMode { rm: 2, tn: 2, ..TILE_NONE },
    TileMode { rm: 4, tn: 1, ..TILE_NONE },
    TileMode { sg_m: 2, tn: 1, ..TILE_NONE },
    TileMode { sg_m: 2, tn: 2, ..TILE_NONE },
    TileMode { sg_m: 4, tn: 1, ..TILE_NONE },
    TileMode { sg_m: 4, tn: 2, ..TILE_NONE },
];

const DECODE_M1_TILES: [TileMode; 5] = [
    TileMode { tn: 1, compact_m1: false, ..TILE_NONE },
    TileMode { tn: 2, compact_m1: false, ..TILE_NONE },
    TileMode { tn: 1, compact_m1: true, ..TILE_NONE },
    TileMode { tn: 2, compact_m1: true, ..TILE_NONE },
    TileMode { tn: 4, compact_m1: true, ..TILE_NONE },
];

const DECODE_BATCH_TILES: [TileMode; 3] = [
    TileMode { tn: 1, compact_m1: false, ..TILE_NONE },
    TileMode { tn: 2, compact_m1: false, ..TILE_NONE },
    TileMode { tn: 4, compact_m1: false, ..TILE_NONE },
];

const PF_VALS: [u8; 3] = [0, 1, 2];
const UNROLL_VALS: [u8; 3] = [0, 2, 4];
const SWIZZLE_VALS: [u8; 4] = [1, 2, 4, 8];
const SK_VALS_ALL: [u8; 5] = [0, 1, 2, 4, 8];

fn tiles_for(key: ShapeKey, last_rows: u32) -> &'static [TileMode] {
    if key.phase == Phase::Prefill {
        return &PREFILL_TILES;
    }
    if last_rows <= 1 {
        &DECODE_M1_TILES
    } else {
        &DECODE_BATCH_TILES
    }
}

fn is_allowed_regime(g: Genome, key: ShapeKey, last_rows: u32) -> bool {
    !(key.phase == Phase::Decode && last_rows > 1 && g.compact_m1)
}

fn next_rand(state: &mut u64) -> u64 {
    let mut x = if *state == 0 {
        0x9e37_79b9_7f4a_7c15
    } else {
        *state
    };
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[allow(clippy::too_many_arguments, reason = "mirrors upstream genome construction fields")]
fn genome_from_tile(
    t: TileMode,
    pf: u8,
    ur: u8,
    sw: u8,
    ld: bool,
    ix: bool,
    mtg: bool,
    sk: u8,
) -> Genome {
    Genome {
        rm: t.rm,
        sg_m: t.sg_m,
        tn: t.tn,
        pf,
        unroll: ur,
        swizzle: sw,
        inline_sums: ix,
        max_tg: mtg,
        long_dispatch: ld,
        compact_m1: t.compact_m1,
        sk_override: sk,
    }
}

/// Counts the exact number of valid reachable genomes for a pathway under its
/// current row regime (`explore.zig:89  pub fn countReachable`).
#[must_use]
pub fn count_reachable(key: ShapeKey, last_rows: u32, allow_sk: bool) -> u16 {
    let mut total: u32 = 0;
    let tiles = tiles_for(key, last_rows);
    let swizzles: &[u8] = if key.phase == Phase::Prefill {
        &SWIZZLE_VALS
    } else {
        &[1]
    };
    let longs: &[bool] = &[false];
    let ixs_opts: &[bool] = if key.phase == Phase::Decode && !key.external_sums {
        &[false, true]
    } else {
        &[false]
    };
    let sk_opts: &[u8] = if allow_sk { &SK_VALS_ALL } else { &[0] };
    for &t in tiles {
        for &pf in &PF_VALS {
            for &ur in &UNROLL_VALS {
                for &sw in swizzles {
                    for &ld in longs {
                        for &ix in ixs_opts {
                            for mtg in [false, true] {
                                for &sk in sk_opts {
                                    if sk == key.sk {
                                        continue;
                                    }
                                    let g = genome_from_tile(t, pf, ur, sw, ld, ix, mtg, sk);
                                    if g.is_valid(&key, allow_sk) {
                                        total += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    total.min(u32::from(MAX_EXPLORED_PER_SHAPE)) as u16
}

/// Proposes the next never-before-tested evolutionary candidate (Elite/Hall
/// crossover -> multi-gene leap -> sweep)
/// (`explore.zig:137  pub fn nextForageCandidate`).
#[allow(clippy::too_many_arguments, reason = "mirrors upstream nextForageCandidate signature")]
pub fn next_forage_candidate(
    key: ShapeKey,
    last_rows: u32,
    allow_sk: bool,
    champion: Genome,
    elites: &[Genome],
    hall: &[HallEntry],
    visited: &VisitedSet,
    rng_state: &mut u64,
) -> Option<ForageProposal> {
    if visited.count >= MAX_EXPLORED_PER_SHAPE {
        return None;
    }

    let mut bred = [Genome::default(); 8];
    for &el in elites {
        if el == champion {
            continue;
        }
        let nb = Genome::crossover_breed(&key, champion, el, allow_sk, &mut bred);
        for &cand in &bred[..nb] {
            if is_allowed_regime(cand, key, last_rows) && !visited.contains(cand) {
                return Some(ForageProposal::new(cand, JobOrigin::Breed));
            }
        }
    }
    if elites.len() >= 3 {
        let nb = Genome::crossover_breed(&key, elites[1], elites[2], allow_sk, &mut bred);
        for &cand in &bred[..nb] {
            if is_allowed_regime(cand, key, last_rows) && !visited.contains(cand) {
                return Some(ForageProposal::new(cand, JobOrigin::Breed));
            }
        }
    }
    for he in hall {
        if is_allowed_regime(he.genome, key, last_rows)
            && he.genome.is_valid(&key, allow_sk)
            && !visited.contains(he.genome)
        {
            return Some(ForageProposal {
                genome: he.genome,
                origin: JobOrigin::Transfer,
                donor_id: he.source_id,
            });
        }
        let nb = Genome::crossover_breed(&key, champion, he.genome, allow_sk, &mut bred);
        for &cand in &bred[..nb] {
            if is_allowed_regime(cand, key, last_rows) && !visited.contains(cand) {
                return Some(ForageProposal {
                    genome: cand,
                    origin: JobOrigin::Breed,
                    donor_id: he.source_id,
                });
            }
        }
    }

    for attempt in 0..28 {
        let flips: usize = if attempt < 16 { 2 } else { 3 };
        let cand = mutate_multi(
            champion,
            key,
            last_rows,
            allow_sk,
            flips,
            attempt >= 20,
            rng_state,
        );
        if cand.is_valid(&key, allow_sk)
            && is_allowed_regime(cand, key, last_rows)
            && !visited.contains(cand)
        {
            return Some(ForageProposal::new(cand, JobOrigin::Forage));
        }
    }

    deterministic_sweep(
        key,
        last_rows,
        allow_sk,
        visited,
        next_rand(rng_state),
    )
}

fn mutate_multi(
    base: Genome,
    key: ShapeKey,
    last_rows: u32,
    allow_sk: bool,
    flips: usize,
    escape_tile: bool,
    rng: &mut u64,
) -> Genome {
    let mut g = base;
    let tiles = tiles_for(key, last_rows);
    if escape_tile && tiles.len() > 1 {
        let t = tiles[(next_rand(rng) % tiles.len() as u64) as usize];
        g.rm = t.rm;
        g.sg_m = t.sg_m;
        g.tn = t.tn;
        g.compact_m1 = t.compact_m1;
    }
    let max_gene: u64 = if allow_sk { 7 } else { 6 };
    for _ in 0..flips {
        match next_rand(rng) % max_gene {
            0 => {
                let t = tiles[(next_rand(rng) % tiles.len() as u64) as usize];
                g.rm = t.rm;
                g.sg_m = t.sg_m;
                g.tn = t.tn;
                g.compact_m1 = t.compact_m1;
            }
            1 => g.pf = PF_VALS[(next_rand(rng) % PF_VALS.len() as u64) as usize],
            2 => {
                g.unroll = UNROLL_VALS[(next_rand(rng) % UNROLL_VALS.len() as u64) as usize];
            }
            3 => g.max_tg = !g.max_tg,
            4 => {
                if key.phase == Phase::Prefill {
                    g.swizzle = SWIZZLE_VALS
                        [(next_rand(rng) % SWIZZLE_VALS.len() as u64) as usize];
                } else if !key.external_sums {
                    g.inline_sums = !g.inline_sums;
                } else {
                    g.pf = PF_VALS[(next_rand(rng) % PF_VALS.len() as u64) as usize];
                }
            }
            5 => {
                if key.phase == Phase::Prefill {
                    g.unroll = UNROLL_VALS
                        [(next_rand(rng) % UNROLL_VALS.len() as u64) as usize];
                } else if last_rows <= 1 {
                    g.compact_m1 = !g.compact_m1;
                } else {
                    g.tn = if g.tn == 2 { 1 } else { 2 };
                }
            }
            _ => {
                let sk = SK_VALS_ALL[(next_rand(rng) % SK_VALS_ALL.len() as u64) as usize];
                g.sk_override = if sk == key.sk { 0 } else { sk };
            }
        }
    }
    g
}

fn deterministic_sweep(
    key: ShapeKey,
    last_rows: u32,
    allow_sk: bool,
    visited: &VisitedSet,
    start_seed: u64,
) -> Option<ForageProposal> {
    let tiles = tiles_for(key, last_rows);
    let swizzles: &[u8] = if key.phase == Phase::Prefill {
        &SWIZZLE_VALS
    } else {
        &[1]
    };
    let longs: &[bool] = &[false];
    let ixs_opts: &[bool] = if key.phase == Phase::Decode && !key.external_sums {
        &[false, true]
    } else {
        &[false]
    };
    let sk_opts: &[u8] = if allow_sk { &SK_VALS_ALL } else { &[0] };
    let t_off = (start_seed % tiles.len() as u64) as usize;
    for ti in 0..tiles.len() {
        let t = tiles[(ti + t_off) % tiles.len()];
        for &pf in &PF_VALS {
            for &ur in &UNROLL_VALS {
                for &sw in swizzles {
                    for &ld in longs {
                        for &ix in ixs_opts {
                            for mtg in [false, true] {
                                for &sk in sk_opts {
                                    if sk == key.sk {
                                        continue;
                                    }
                                    let g = genome_from_tile(t, pf, ur, sw, ld, ix, mtg, sk);
                                    if g.is_valid(&key, allow_sk) && !visited.contains(g) {
                                        return Some(ForageProposal::new(
                                            g,
                                            JobOrigin::Forage,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::myelin::policy::{HallOfFame, Regime};

    /// Mirrors `explore.zig:300` test "explore: visited dedup, hall breeding,
    /// and full space exhaustion proof".
    #[test]
    fn explore_visited_dedup_hall_breeding_and_exhaustion_proof() {
        let key = ShapeKey {
            n: 5120,
            k: 5120,
            bits: 4,
            group: 64,
            sk: 4,
            phase: Phase::Decode,
            external_sums: true,
            ..ShapeKey::default()
        };
        let total = count_reachable(key, 16, false);
        assert_eq!(48, total);

        let mut visited = VisitedSet::default();
        let base = Genome::baseline(false);
        assert!(visited.insert(base));
        assert!(!visited.insert(base));

        let mut rng: u64 = 42;
        let mut hall = HallOfFame::default();
        hall.record(
            Regime::DecodeBatch,
            Genome {
                tn: 2,
                pf: 0,
                unroll: 4,
                max_tg: true,
                ..Genome::default()
            },
            7.5,
            2,
        );

        let mut found: u16 = 1;
        while let Some(prop) = next_forage_candidate(
            key,
            16,
            false,
            base,
            &[],
            hall.slice(Regime::DecodeBatch),
            &visited,
            &mut rng,
        ) {
            assert!(prop.genome.is_valid(&key, false));
            assert!(!prop.genome.compact_m1);
            assert!(visited.insert(prop.genome));
            found += 1;
            assert!(found <= total);
        }
        assert_eq!(total, found);
    }

    /// Port-added: visited reset/cap, prefill/sk reachability, elite breeding
    /// and deterministic exhaustion after every reachable genome is marked.
    #[test]
    fn explore_edges_and_prefill() {
        let key = ShapeKey {
            n: 5120,
            k: 5120,
            bits: 4,
            group: 64,
            sk: 4,
            phase: Phase::Decode,
            external_sums: true,
            ..ShapeKey::default()
        };
        let prefill = ShapeKey {
            phase: Phase::Prefill,
            ..key
        };
        assert_eq!(48, count_reachable(key, 16, false));
        assert!(count_reachable(key, 16, true) > 48);
        assert!(count_reachable(prefill, 16, false) > 0);

        let base = Genome::baseline(false);
        let mut visited = VisitedSet::default();
        assert!(!visited.contains(base));
        assert!(visited.insert(base));
        visited.reset();
        assert_eq!(0, visited.count);
        assert!(!visited.contains(base));

        // count cap stops insertion after MAX_EXPLORED_PER_SHAPE
        let mut full = VisitedSet {
            count: MAX_EXPLORED_PER_SHAPE,
            ..VisitedSet::default()
        };
        assert!(!full.insert(base));

        // zero rng seed still produces a valid candidate
        let mut rng: u64 = 0;
        let empty = VisitedSet::default();
        let first = next_forage_candidate(key, 16, false, base, &[], &[], &empty, &mut rng);
        assert!(first.is_some());

        // mark every reachable in-regime genome; search must exhaust to None
        let mut all = VisitedSet::default();
        for t in tiles_for(key, 16) {
            for &pf in &PF_VALS {
                for &ur in &UNROLL_VALS {
                    for mtg in [false, true] {
                        let g = genome_from_tile(*t, pf, ur, 1, false, false, mtg, 0);
                        if g.is_valid(&key, false) && is_allowed_regime(g, key, 16) {
                            all.insert(g);
                        }
                    }
                }
            }
        }
        let mut rng2: u64 = 42;
        assert!(next_forage_candidate(key, 16, false, base, &[], &[], &all, &mut rng2).is_none());

        // prefill breeding with an elite returns a breed proposal
        let elite = Genome {
            rm: 2,
            tn: 2,
            swizzle: 4,
            pf: 2,
            ..Genome::default()
        };
        let mut rng3: u64 = 99;
        let prop = next_forage_candidate(
            prefill,
            4,
            true,
            base,
            &[elite],
            &[],
            &empty,
            &mut rng3,
        );
        assert!(prop.is_some());
    }
}
