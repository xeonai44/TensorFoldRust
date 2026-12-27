//! The rows a prompt pass takes: what the policy asks, the fallback that
//! keeps a stream or a cache, a piece, a step.
//!
//! Port of `zig/src/families/qwen3_5/backend/hip/engine/prompt_rows.zig` (167
//! lines) and its nine tests.

use tensorfold_hip::policy::{narrows, Policy};

use crate::hip_prefix::CHUNK as PREFIX_CHUNK;

/// Rows of one prefill step (upstream `forward.zig:16  pub const SPAN`).
pub const SPAN: usize = 2048;

/// Bytes a prompt cache claims beside the streams: what `--prompt-cache-gib`
/// gave, or 0 when it may pass the cap (upstream `prompt_rows.zig:55  claim`).
#[must_use]
pub fn claim(flag: Option<u64>, over_cap: bool) -> u64 {
    if over_cap {
        0
    } else {
        flag.unwrap_or(0)
    }
}

/// The rows a policy asks of a prompt pass: its step, no less than the rows a
/// chunk takes while other streams decode (`prompt_rows.zig:8  asked`).
#[must_use]
pub fn asked(policy: &Policy) -> usize {
    policy.prefill_step.max(policy.fill_rows) as usize
}

/// The rows an engine opens with: the policy's, or the chunk for a bf16
/// checkpoint (rocBLAS bits follow the rows) (`prompt_rows.zig:13  opening`).
#[must_use]
pub fn opening(policy: &Policy, plain: bool) -> usize {
    if plain {
        PREFIX_CHUNK
    } else {
        asked(policy)
    }
}

/// The smaller rows admission starts from: the plain step behind a GPU's
/// larger default, if below `want` (null: none) (`prompt_rows.zig:18  fallback`).
#[must_use]
pub fn fallback(policy: &Policy, plain_step: Option<u32>, want: usize) -> Option<usize> {
    let plain = plain_step?;
    let rows = (plain as usize).max(policy.fill_rows as usize);
    if rows < want { Some(rows) } else { None }
}

/// The rows a server took; the rows its policy asked where the fallback's
/// replaced them, and whether for the cache (`prompt_rows.zig:26  Opened`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Opened {
    pub rows: usize,
    pub narrowed: Option<usize>,
    pub cache: bool,
}

impl Opened {
    /// What the startup line says after the rows taken: the rows asked for and
    /// what they would cost, if they gave way (`prompt_rows.zig:32  note`).
    #[must_use]
    pub fn note(&self) -> String {
        let Some(n) = self.narrowed else {
            return String::new();
        };
        let cost = if self.cache {
            "leave less than the prompt cache"
        } else {
            "admit fewer of the streams"
        };
        format!(" ({n}-row chunks would {cost} asked for)")
    }
}

/// `want` rows, or `small` when the larger scratch costs a stream `small`'s
/// admits (`beside` bytes) or the `cache` (`prompt_rows.zig:59  settle`).
#[must_use]
pub fn settle(
    want: usize,
    small: usize,
    room: u64,
    cache: u64,
    larger: u64,
    smaller: u64,
    beside: u64,
) -> Opened {
    // the admitted streams count as one: the larger scratch holds them all, or costs one the server asked for
    if narrows(room, 0, larger, smaller, beside, 1) {
        return Opened {
            rows: small,
            narrowed: Some(want),
            cache: false,
        };
    }
    // a cache a flag asked for is sized after the rows from what they leave: it rides as `narrows`'s slots
    let lost = narrows(room, cache, larger, smaller, beside, 1);
    if lost {
        Opened {
            rows: small,
            narrowed: Some(want),
            cache: true,
        }
    } else {
        Opened {
            rows: want,
            narrowed: None,
            cache: false,
        }
    }
}

/// The admitted streams' device bytes at some prompt rows: the whole plan,
/// and the share the prompt scratch takes (`prompt_rows.zig:72  Plan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub whole: u64,
    pub prompt: u64,
}

/// `settle` over the streams' plans at `small` and `want` rows (`at(rows)`),
/// with all that grows with the rows (`prompt_rows.zig:76  settled`).
///
/// # Errors
/// Whatever `at` returns.
pub fn settled<E>(
    at: &impl Fn(usize) -> Result<Plan, E>,
    want: usize,
    small: usize,
    room: u64,
    cache: u64,
) -> Result<Opened, E> {
    let at_small = at(small)?;
    let beside = at_small.whole - at_small.prompt;
    // what grows with the rows beside the prompt scratch (a drafter's tap rings) rides with the larger scratch
    let larger = at(want)?.whole - beside;
    Ok(settle(
        want,
        small,
        room,
        cache,
        larger,
        at_small.prompt,
        beside,
    ))
}

/// Rows a plain prompt's piece takes when nothing decodes: the policy's, at
/// most the `held` rows a pass takes (`prompt_rows.zig:84  idle`).
#[must_use]
pub fn idle(held: usize, policy: &Policy) -> usize {
    held.min(asked(policy))
}

/// Rows a pass takes through a layer at once: the policy's once they pass
/// SPAN, at most the `held` rows of a pass (`prompt_rows.zig:89  step`).
#[must_use]
pub fn step(held: usize, policy: &Policy) -> usize {
    held.min(SPAN.max(asked(policy)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_hip::caps::Caps;
    use tensorfold_hip::policy::Env;

    fn igpu() -> Policy {
        Policy::for_caps(Caps::of("gfx1151").unwrap(), 1)
    }

    /// Mirrors `prompt_rows.zig:100` test "a lone gfx1151 opens with its policy's 4,096 rows; gfx1100, a group and prefill_step=1024 keep 1,024".
    #[test]
    fn prompt_rows_opening() {
        assert_eq!(4096, opening(&igpu(), false));
        assert_eq!(
            1024,
            opening(&Policy::for_caps(Caps::of("gfx1100").unwrap(), 1), false)
        );
        assert_eq!(
            1024,
            opening(&Policy::for_caps(Caps::of("gfx1151").unwrap(), 2), false)
        );
        let mut notes = tensorfold_hip::policy::Notes::default();
        let flagged = Policy::resolve_from(igpu(), "prefill_step=1024", Env::NONE, &mut notes).unwrap();
        assert_eq!(1024, opening(&flagged, false));
        assert_eq!(PREFIX_CHUNK, opening(&igpu(), true)); // a bf16 checkpoint keeps the chunk
    }

    /// Mirrors `prompt_rows.zig:111` test "admission has smaller rows to start from only behind a GPU's larger default step".
    #[test]
    fn prompt_rows_fallback() {
        assert_eq!(Some(1024), fallback(&igpu(), Some(1024), 4096));
        assert_eq!(None, fallback(&igpu(), None, 4096)); // a group, or a step a flag asked for
        assert_eq!(None, fallback(&igpu(), Some(1024), PREFIX_CHUNK)); // a bf16 checkpoint's chunk
    }

    /// Mirrors `prompt_rows.zig:115` test "the policy's rows give way only when their scratch costs a stream the server asked for".
    #[test]
    fn prompt_rows_settle_streams() {
        let gib: u64 = 1 << 30;
        let want = Opened {
            rows: 4096,
            narrowed: None,
            cache: false,
        };
        // the streams fit beside either scratch, the second time to the byte: the policy's rows stay
        assert_eq!(want, settle(4096, 1024, 40 * gib, 0, 5 * gib, gib, 20 * gib));
        assert_eq!(want, settle(4096, 1024, 25 * gib, 0, 5 * gib, gib, 20 * gib));
        // they fit only beside the smaller scratch: the fallback's rows, and the rows they replaced for the startup line
        let narrow = Opened {
            rows: 1024,
            narrowed: Some(4096),
            cache: false,
        };
        assert_eq!(narrow, settle(4096, 1024, 25 * gib - 1, 0, 5 * gib, gib, 20 * gib));
        assert_eq!(narrow, settle(4096, 1024, 21 * gib, 0, 30 * gib, gib, 20 * gib));
        // a cache that fits beside neither scratch changes none of it: the plan it is refused from must fit the room
        assert_eq!(narrow, settle(4096, 1024, 21 * gib, 9 * gib, 30 * gib, gib, 20 * gib));
    }

    /// Mirrors `prompt_rows.zig:131` test "a prompt cache a flag asked for that fits beside the fallback's scratch alone takes the fallback's rows".
    #[test]
    fn prompt_rows_cache_narrows() {
        let gib: u64 = 1 << 30;
        let for_cache = Opened {
            rows: 1024,
            narrowed: Some(4096),
            cache: true,
        };
        // 40 GiB of room and 20 of streams: the policy's scratch leaves 15 GiB, the fallback's 19; both ends of the band
        assert_eq!(
            for_cache,
            settle(4096, 1024, 40 * gib, claim(Some(15 * gib + 1), false), 5 * gib, gib, 20 * gib)
        );
        assert_eq!(
            for_cache,
            settle(4096, 1024, 40 * gib, claim(Some(19 * gib), false), 5 * gib, gib, 20 * gib)
        );
    }

    /// Mirrors `prompt_rows.zig:144` test "with no prompt cache asked for, the policy's rows stay wherever their scratch holds the streams".
    #[test]
    fn prompt_rows_no_cache_keeps_policy_rows() {
        let gib: u64 = 1 << 30;
        assert_eq!(
            Opened {
                rows: 4096,
                narrowed: None,
                cache: false
            },
            settle(4096, 1024, 40 * gib, claim(None, false), 5 * gib, gib, 20 * gib)
        );
    }

    /// Mirrors `prompt_rows.zig:151` test "a prompt cache that fits beside the policy's scratch keeps the policy's rows".
    #[test]
    fn prompt_rows_cache_fits_keeps_policy_rows() {
        let gib: u64 = 1 << 30;
        assert_eq!(
            Opened {
                rows: 4096,
                narrowed: None,
                cache: false
            },
            settle(4096, 1024, 40 * gib, claim(Some(15 * gib), false), 5 * gib, gib, 20 * gib)
        );
    }

    /// Mirrors `prompt_rows.zig:158` test "a prompt cache that may pass the cap weighs nothing: the policy's rows stay".
    #[test]
    fn prompt_rows_cache_over_cap_weighs_nothing() {
        let gib: u64 = 1 << 30;
        assert_eq!(
            Opened {
                rows: 4096,
                narrowed: None,
                cache: false
            },
            settle(4096, 1024, 40 * gib, claim(Some(16 * gib), true), 5 * gib, gib, 20 * gib)
        );
    }

    /// The engine's plan for four streams in small: a MiB a prompt row, 4 GiB
    /// a stream, and a drafter's bytes beside each (`prompt_rows.zig:164  Drafted`).
    struct Drafted {
        drafter: bool,
    }

    impl Drafted {
        fn at(&self, rows: usize) -> Plan {
            let mib: u64 = 1 << 20;
            let r = rows as u64;
            // a 256 MiB context, and a tap ring of 64 KiB a row: the drafter's 2,048-row window past the rows a pass writes
            let drafts: u64 = if self.drafter {
                256 * mib + (2048 + r) * 64 * 1024
            } else {
                0
            };
            Plan {
                whole: r * mib + 4 * (4096 * mib + drafts),
                prompt: r * mib,
            }
        }
    }

    /// Mirrors `prompt_rows.zig:183` test "a drafter's contexts and tap rings count with a prompt cache's claim, the larger rows' longer rings too".
    #[test]
    fn prompt_rows_drafter_contexts_count_with_cache() {
        let gib: u64 = 1 << 30;
        let drafted = Drafted { drafter: true };
        let alone = Drafted { drafter: false };
        let at_drafted = |rows: usize| Ok::<Plan, ()>(drafted.at(rows));
        let at_alone = |rows: usize| Ok::<Plan, ()>(alone.at(rows));
        // 30 GiB and an 8 GiB cache: the drafter's 2.5 GiB at 4,096 rows leave too little for it, its 1.75 at 1,024 do not
        let for_cache = Opened {
            rows: 1024,
            narrowed: Some(4096),
            cache: true,
        };
        assert_eq!(
            for_cache,
            settled(&at_drafted, 4096, 1024, 30 * gib, claim(Some(8 * gib), false)).unwrap()
        );
        assert_eq!(
            Opened {
                rows: 4096,
                narrowed: None,
                cache: false
            },
            settled(&at_alone, 4096, 1024, 30 * gib, claim(Some(8 * gib), false)).unwrap()
        );
        // 22 GiB and no cache: the 22.5 GiB plan at 4,096 rows costs a stream, the 18.75 GiB at 1,024 holds all four
        let for_streams = Opened {
            rows: 1024,
            narrowed: Some(4096),
            cache: false,
        };
        assert_eq!(
            for_streams,
            settled(&at_drafted, 4096, 1024, 22 * gib, claim(None, false)).unwrap()
        );
        assert_eq!(
            Opened {
                rows: 4096,
                narrowed: None,
                cache: false
            },
            settled(&at_alone, 4096, 1024, 22 * gib, claim(None, false)).unwrap()
        );
        // the startup line names the rows that gave way and why
        assert_eq!(
            " (4096-row chunks would leave less than the prompt cache asked for)",
            for_cache.note()
        );
        assert_eq!(
            " (4096-row chunks would admit fewer of the streams asked for)",
            for_streams.note()
        );
    }

    /// Mirrors `prompt_rows.zig:211` test "a pass crosses a layer in the policy's rows once they pass the span, never in more rows than it holds".
    #[test]
    fn prompt_rows_step_crosses_layer() {
        assert_eq!(4096, step(4096, &igpu())); // a lone gfx1151's chunk is one step a layer
        assert_eq!(1024, step(1024, &igpu())); // narrowed to the fallback's rows
        assert_eq!(1024, step(1024, &Policy::default()));
        assert_eq!(SPAN, step(9000, &Policy::default())); // a check's longest prompt keeps the span
    }
}
