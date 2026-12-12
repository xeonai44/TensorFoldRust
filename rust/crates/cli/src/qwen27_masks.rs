//! Qwen27 grammar admission, host sampling and proposal pruning share the lane
//! constraint.
//!
//! Port of `zig/src/native/qwen27_masks.zig` (83 lines).

/// Qwen27 shares the lane constraint.
pub const SUPPORTED: bool = true;

/// The grammar walk a prune drives (upstream's generic `Constraint`).
pub trait MaskConstraint {
    /// The matcher's refusal.
    type Error;

    fn finished(&self) -> bool;
    fn next(&mut self) -> Result<Option<Vec<u32>>, Self::Error>;
    fn follow(&mut self, token: u32) -> Result<bool, Self::Error>;
    fn rollback(&mut self, n: usize) -> Result<(), Self::Error>;
    fn active(&self) -> bool;
    fn set_active(&mut self, active: bool);
}

/// A draft tree: each node's token, parent (-1 at the root) and score.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tree {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
    pub scores: Vec<f64>,
}

/// A draw's refusal: the mask's shape or the delegate's own error.
#[derive(Debug, PartialEq, Eq)]
pub enum DrawError<E> {
    InvalidQwenMasks,
    Draw(E),
}

impl<E: std::fmt::Display> std::fmt::Display for DrawError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DrawError::InvalidQwenMasks => f.write_str("InvalidQwenMasks"),
            DrawError::Draw(e) => e.fmt(f),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for DrawError<E> {}

/// A draw with an optional grammar mask: the mask, when present, has one word a
/// 32 logits exactly.
///
/// Upstream: `qwen27_masks.zig:5  pub fn draw`.
///
/// # Errors
/// [`DrawError::InvalidQwenMasks`] for a mask of another length, else the
/// delegate's.
pub fn draw<S, E>(
    logits: &[u16],
    sampling: &S,
    position: u64,
    mask: &[u32],
    draw: impl FnOnce(&[u16], &S, u64, &[u32]) -> Result<u32, E>,
) -> Result<u32, DrawError<E>> {
    if !mask.is_empty() && mask.len() != logits.len().div_ceil(32) {
        return Err(DrawError::InvalidQwenMasks);
    }
    draw(logits, sampling, position, mask).map_err(DrawError::Draw)
}

/// The prune's refusal: the tree's shape or the matcher's.
#[derive(Debug, PartialEq, Eq)]
pub enum Error<E> {
    BadDraftParents,
    Constraint(E),
}

impl<E: std::fmt::Display> std::fmt::Display for Error<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadDraftParents => f.write_str("BadDraftParents"),
            Error::Constraint(e) => e.fmt(f),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for Error<E> {}

/// Prunes a draft tree to the nodes an accepted path reaches, replacing the
/// tree.
///
/// Upstream: `qwen27_masks.zig:10  pub fn prune`.
///
/// # Errors
/// [`Error::BadDraftParents`] for a malformed tree, else the matcher's.
pub fn prune<C: MaskConstraint>(
    constraint: Option<&mut C>,
    opening: Option<u32>,
    tree: &mut Tree,
) -> Result<(), Error<C::Error>> {
    let Some(c) = constraint else {
        return Ok(());
    };
    let n = tree.tokens.len();
    if tree.parents.len() != n || tree.scores.len() != n {
        return Err(Error::BadDraftParents);
    }
    let mut map = vec![-1i32; n];
    let mut path = vec![0usize; n];
    let mut count: usize = 0;
    for node in 0..n {
        let parent = tree.parents[node];
        if parent < -1 || parent as i64 >= node as i64 {
            return Err(Error::BadDraftParents);
        }
        if parent >= 0 && map[parent as usize] < 0 {
            continue;
        }
        let mut size: usize = 0;
        let mut at: i32 = node as i32;
        while at >= 0 {
            path[size] = at as usize;
            size += 1;
            at = tree.parents[at as usize];
        }
        if accepted(c, opening, &tree.tokens, &path[..size]).map_err(Error::Constraint)? {
            map[node] = count as i32;
            count += 1;
        }
    }
    if count == n {
        return Ok(());
    }
    let mut tokens = vec![0u32; count];
    let mut parents = vec![0i32; count];
    let mut scores = vec![0f64; count];
    for (node, &mapped) in map.iter().enumerate() {
        if mapped >= 0 {
            let i = mapped as usize;
            tokens[i] = tree.tokens[node];
            parents[i] = if tree.parents[node] < 0 {
                -1
            } else {
                map[tree.parents[node] as usize]
            };
            scores[i] = tree.scores[node];
        }
    }
    *tree = Tree {
        tokens,
        parents,
        scores,
    };
    Ok(())
}

/// Whether a path is accepted, restoring the active state afterwards.
fn accepted<C: MaskConstraint>(
    c: &mut C,
    opening: Option<u32>,
    tokens: &[u32],
    path: &[usize],
) -> Result<bool, C::Error> {
    let active = c.active();
    let result = (|| {
        let mut taken: usize = 0;
        let valid = match walk(c, opening, tokens, path, &mut taken) {
            Ok(valid) => valid,
            Err(err) => {
                c.rollback(taken)?;
                return Err(err);
            }
        };
        c.rollback(taken)?;
        Ok(valid)
    })();
    c.set_active(active);
    result
}

fn walk<C: MaskConstraint>(
    c: &mut C,
    opening: Option<u32>,
    tokens: &[u32],
    path: &[usize],
    taken: &mut usize,
) -> Result<bool, C::Error> {
    if let Some(token) = opening {
        if !follow(c, token, taken)? {
            return Ok(false);
        }
    }
    for &p in path.iter().rev() {
        if !follow(c, tokens[p], taken)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn follow<C: MaskConstraint>(c: &mut C, token: u32, taken: &mut usize) -> Result<bool, C::Error> {
    if c.finished() {
        return Ok(false);
    }
    if let Some(mask) = c.next()? {
        if token as usize / 32 >= mask.len()
            || mask[token as usize / 32] & (1u32 << (token % 32)) == 0
        {
            return Ok(false);
        }
        if !c.follow(token)? {
            return Ok(false);
        }
        *taken += 1;
    } else {
        let _ = c.follow(token)?;
    }
    Ok(true)
}

impl MaskConstraint for tensorfold_lanes::grammar::Constraint {
    type Error = tensorfold_lanes::grammar::Error;

    fn finished(&self) -> bool {
        tensorfold_lanes::grammar::Constraint::finished(self)
    }

    fn next(&mut self) -> Result<Option<Vec<u32>>, Self::Error> {
        tensorfold_lanes::grammar::Constraint::next(self)
    }

    fn follow(&mut self, token: u32) -> Result<bool, Self::Error> {
        tensorfold_lanes::grammar::Constraint::follow(self, token)
    }

    fn rollback(&mut self, n: usize) -> Result<(), Self::Error> {
        tensorfold_lanes::grammar::Constraint::rollback(self, n)
    }

    fn active(&self) -> bool {
        tensorfold_lanes::grammar::Constraint::active(self)
    }

    fn set_active(&mut self, active: bool) {
        tensorfold_lanes::grammar::Constraint::set_active(self, active);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A path grammar: the tokens of `want` in order, then finished.
    struct Path {
        want: Vec<u32>,
        at: usize,
        log: Vec<usize>,
        active: bool,
    }

    impl Path {
        fn new(want: &[u32]) -> Path {
            Path {
                want: want.to_vec(),
                at: 0,
                log: Vec::new(),
                active: true,
            }
        }
    }

    impl MaskConstraint for Path {
        type Error = &'static str;

        fn finished(&self) -> bool {
            self.at > self.want.len()
        }

        fn next(&mut self) -> Result<Option<Vec<u32>>, Self::Error> {
            let mut mask = [0u32; 4];
            if let Some(&t) = self.want.get(self.at) {
                mask[t as usize / 32] |= 1 << (t % 32);
            }
            Ok(Some(mask.to_vec()))
        }

        fn follow(&mut self, token: u32) -> Result<bool, Self::Error> {
            if self.want.get(self.at) != Some(&token) {
                return Ok(false);
            }
            self.log.push(self.at);
            self.at += 1;
            Ok(true)
        }

        fn rollback(&mut self, n: usize) -> Result<(), Self::Error> {
            for _ in 0..n {
                self.at = self.log.pop().ok_or("nothing taken")?;
            }
            Ok(())
        }

        fn active(&self) -> bool {
            self.active
        }

        fn set_active(&mut self, active: bool) {
            self.active = active;
        }
    }

    fn tree() -> Tree {
        Tree {
            tokens: vec![0, 1, 2],
            parents: vec![-1, 0, 1],
            scores: vec![1.0, 2.0, 3.0],
        }
    }

    /// Upstream has no walks for this file; these pin the mask width and the
    /// pruned tree.
    #[test]
    fn the_mask_width_is_checked_before_the_draw() {
        let logits = [0u16; 32];
        let got = draw(&logits, &(), 0, &[1], |l, _, _, m| {
            Ok::<u32, ()>(l.len() as u32 + m.len() as u32)
        });
        assert_eq!(got, Ok(33));
        assert_eq!(
            draw(&logits, &(), 0, &[1, 2], |_, _, _, _| Ok::<u32, ()>(0)),
            Err(DrawError::InvalidQwenMasks)
        );
        assert_eq!(
            draw(&logits, &(), 0, &[], |_, _, _, _| Err::<u32, _>(())),
            Err(DrawError::Draw(()))
        );
    }

    #[test]
    fn a_prune_keeps_the_accepted_path() {
        let mut t = tree();
        let mut c = Path::new(&[0, 1]);
        prune(Some(&mut c), None, &mut t).expect("a prune");
        assert_eq!(
            t,
            Tree {
                tokens: vec![0, 1],
                parents: vec![-1, 0],
                scores: vec![1.0, 2.0],
            }
        );
        assert_eq!(c.at, 0, "the walk rolled back");
        assert!(c.active, "the active state was restored");
        // the opening token is followed first
        let mut t = tree();
        let mut c = Path::new(&[9, 0]);
        prune(Some(&mut c), Some(9), &mut t).expect("a prune");
        assert_eq!(t.tokens, vec![0]);
        // no constraint leaves the tree
        let mut t = tree();
        prune::<Path>(None, None, &mut t).expect("no constraint");
        assert_eq!(t, tree());
    }

    #[test]
    fn malformed_trees_are_refused() {
        let mut c = Path::new(&[0]);
        let mut t = Tree {
            tokens: vec![0],
            parents: vec![-1, 0],
            scores: vec![1.0],
        };
        assert_eq!(
            prune(Some(&mut c), None, &mut t),
            Err(Error::BadDraftParents)
        );
        let mut t = Tree {
            tokens: vec![0, 1],
            parents: vec![-1, 2],
            scores: vec![1.0, 2.0],
        };
        assert_eq!(
            prune(Some(&mut c), None, &mut t),
            Err(Error::BadDraftParents)
        );
        let mut t = Tree {
            tokens: vec![0, 1],
            parents: vec![-2, 0],
            scores: vec![1.0, 2.0],
        };
        assert_eq!(
            prune(Some(&mut c), None, &mut t),
            Err(Error::BadDraftParents)
        );
        // a node whose parent was pruned is skipped
        let mut c = Path::new(&[0]);
        let mut t = tree();
        prune(Some(&mut c), None, &mut t).expect("a prune");
        assert_eq!(t.tokens, vec![0]);
    }
}
