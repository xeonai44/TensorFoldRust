//! Verify a comb against serial target decisions at every chain depth,
//! rejection and runner-up acceptance.
//!
//! Port of `zig/src/core/lanes/comb_test.zig` (35 lines; 1 walk at `:6`).
//! The walk uses `accept::target_pick` (mirroring `accept.zig:60`).

use tensorfold_lanes::accept;
use tensorfold_lanes::comb;

/// Upstream: `comb_test.zig:6  test "comb: serial target tokens survive every
/// rejection and runner-up leaf"`.
#[test]
fn serial_target_tokens_survive_every_rejection_and_runner_up_leaf() {
    let chain = [10u32, 20, 30, 40];
    let seconds = [11u32, 21, 31, 41];
    let tree = comb::plan(&chain, &seconds, 8).unwrap();
    let parents = accept::row_parents(tree.tokens.len() + 1, Some(&tree.parents));
    let mut tokens = [0u32; 9];
    tokens[0] = 1;
    tokens[1..].copy_from_slice(&tree.tokens);
    for stop in 0..chain.len() + 1 {
        for runner_up in [false, true] {
            let mut picks = [99u32; 9];
            for (depth, pick) in picks.iter_mut().enumerate().take(stop) {
                *pick = chain[depth];
            }
            if stop < chain.len() {
                picks[stop] = if runner_up { seconds[stop] } else { 98 };
            }
            let path = accept::accept_path(&tokens, &parents, &picks);
            let took_leaf = runner_up && stop < chain.len();
            assert_eq!(1 + stop + usize::from(took_leaf), path.len());
            for (depth, &row) in path[1..].iter().enumerate() {
                let serial = if depth < stop {
                    chain[depth]
                } else {
                    seconds[depth]
                };
                assert_eq!(serial, accept::target_pick(&picks, &parents, row));
                assert_eq!(serial, tokens[row as usize]);
            }
            assert_eq!(
                if took_leaf || stop == chain.len() {
                    99
                } else {
                    98
                },
                picks[*path.last().unwrap() as usize]
            );
        }
    }
}
