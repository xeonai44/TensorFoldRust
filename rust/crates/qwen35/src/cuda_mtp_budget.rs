//! Keep zero-budget context absorption outside a scored MTP batch.
//!
//! Port of `zig/src/families/qwen3_5/cuda_mtp_budget.zig` (45 lines), including
//! its inline walk at `:22`. Zig's `@hasDecl(d.*, "absorbOne")` fallback becomes
//! the [`Absorber`] trait; the Rust `cuda_mtp_absorb` host slice has no device
//! `absorbOne` yet, so every caller supplies its absorber method.
//!
//! Upstream's `test { _ = @import("cuda_native_grants_test.zig"); }` at `:43`
//! imports two host scheduling walks: the Qwen MTP head-cost walk is mirrored in
//! [`crate::cuda_mtp_contract`]; the zero-grant Qwen MTP/DFlash long-skip walk
//! calls `lanes.shared_draft_check.check`, which Rust keeps in the lanes
//! integration suite (`lanes/tests/shared_draft_check.rs`).

use tensorfold_lanes::drafter::Absorb;

/// A backend whose engine absorbs committed rows without scoring proposals.
pub trait Absorber {
    type Error;

    /// Upstream: `d.absorbOne(it)` / `cuda_mtp_absorb.absorbOne(d, it)`.
    fn absorb_one(&mut self, item: &Absorb<'_, '_>) -> Result<(), Self::Error>;
}

fn copy_absorb<'a, 's>(it: &Absorb<'a, 's>) -> Absorb<'a, 's> {
    Absorb {
        stream: it.stream,
        features: it.features,
        start: it.start,
        follow: it.follow,
        rows: it.rows,
        prompt: it.prompt,
        propose: it.propose,
        offered: it.offered,
    }
}

/// Absorb every non-proposal item now and return the proposal items in `out`.
///
/// Upstream: `cuda_mtp_budget.zig:5  pub fn active`.
///
/// # Errors
/// The backend absorber's refusal.
pub fn active<'a, 's, 'out, D: Absorber>(
    d: &mut D,
    items: &[Absorb<'a, 's>],
    out: &'out mut [Absorb<'a, 's>],
) -> Result<&'out [Absorb<'a, 's>], D::Error> {
    let mut n = 0usize;
    for it in items {
        if !it.propose {
            d.absorb_one(it)?;
            continue;
        }
        out[n] = copy_absorb(it);
        n += 1;
    }
    Ok(&out[..n])
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_lanes::backend::{Dtype, Features, Space};

    struct Fake {
        rows: usize,
    }

    impl Absorber for Fake {
        type Error = ();

        fn absorb_one(&mut self, it: &Absorb<'_, '_>) -> Result<(), ()> {
            assert!(!it.propose);
            self.rows += it.follow.len();
            Ok(())
        }
    }

    fn features() -> Features {
        Features {
            space: Space::Host,
            dtype: Dtype::Bf16,
            buffer: 0,
            offset: 0,
            rows: 0,
            row_bytes: 0,
            device: 0,
            ready: None,
            normalized: None,
        }
    }

    fn item<'a>(propose: bool, follow: &'a [u32]) -> Absorb<'a, 'static> {
        Absorb {
            stream: std::ptr::null_mut(),
            features: features(),
            start: 0,
            follow,
            rows: None,
            prompt: false,
            propose,
            offered: 0,
        }
    }

    /// Mirrors `cuda_mtp_budget.zig:22  test "zero grant: Qwen CUDA MTP absorbs
    /// committed rows without scoring them"`.
    #[test]
    fn zero_grant_qwen_cuda_mtp_absorbs_committed_rows_without_scoring_them() {
        let mut f = Fake { rows: 0 };
        let committed = item(false, &[13, 17]);
        let mut out = [item(false, &[]), item(false, &[]), item(false, &[])];
        for _ in 0..180 {
            assert_eq!(
                0,
                active(&mut f, std::slice::from_ref(&committed), &mut out)
                    .unwrap()
                    .len()
            );
        }
        assert_eq!(360, f.rows);
        let mut out = [item(false, &[]), item(false, &[]), item(false, &[])];
        let got = active(
            &mut f,
            &[item(true, &[1]), item(false, &[2, 3]), item(true, &[4])],
            &mut out,
        )
        .unwrap();
        assert_eq!(2, got.len());
        for q in got {
            assert!(q.propose);
        }
        assert_eq!(362, f.rows);
    }
}
