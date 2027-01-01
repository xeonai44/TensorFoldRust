//! Walk `comb` against serial target decisions at every chain depth, rejection
//! and runner-up acceptance.
//!
//! Mirrors `zig/src/core/lanes/comb_test.zig` (35 lines, 1 walk). Test-only:
//! the production `comb::plan` and `accept` helpers are already ported.

use crate::accept;
use crate::comb;

/// Mirrors `comb_test.zig:6` test "comb: serial target tokens survive every
/// rejection and runner-up leaf".
#[test]
fn serial_target_tokens_survive_every_rejection_and_runner_up_leaf() {
    let chain = [10u32, 20, 30, 40];
    let seconds = [11u32, 21, 31, 41];
    let tree = comb::plan(&chain, &seconds, 8).unwrap();
    let parents = accept::row_parents(tree.tokens.len() + 1, Some(&tree.parents));
    let mut tokens = [1u32; 9];
    tokens[1..].copy_from_slice(&tree.tokens);
    for stop in 0..=chain.len() {
        for runner_up in [false, true] {
            let mut picks = [99u32; 9];
            picks[..stop].copy_from_slice(&chain[..stop]);
            if stop < chain.len() {
                picks[stop] = if runner_up { seconds[stop] } else { 98 };
            }
            let path = accept::accept_path(&tokens, &parents, &picks);
            let took_leaf = runner_up && stop < chain.len();
            assert_eq!(path.len(), 1 + stop + usize::from(took_leaf));
            for (depth, &row) in path[1..].iter().enumerate() {
                let serial = if depth < stop {
                    chain[depth]
                } else {
                    seconds[depth]
                };
                assert_eq!(accept::target_pick(&picks, &parents, row), serial);
                assert_eq!(tokens[row as usize], serial);
            }
            assert_eq!(
                picks[*path.last().unwrap() as usize],
                if took_leaf || stop == chain.len() {
                    99
                } else {
                    98
                }
            );
        }
    }
}
