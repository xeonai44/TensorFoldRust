//! Explicit component geometry for the Maxwell RFC, without an inferred
//! checkpoint schema or serving registration.
//!
//! Port of `zig/src/families/maxwell/config.zig` (32 lines).

use tensorfold_core::sparse_index::Policy;

use crate::Error;

/// The component geometry a Maxwell deployment declares
/// (upstream `config.zig:5` `Components`).
#[derive(Clone, Debug, PartialEq)]
pub struct Components {
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub experts: usize,
    pub topk: usize,
    pub expert_width: usize,
    pub streams: usize,
    pub block_tokens: usize,
    pub selection: Policy,
}

impl Components {
    /// Upstream `config.zig:16  pub fn validate(c: Components) !void`.
    ///
    /// Refuses zero/overflowing geometry, more than 4096 experts, stream
    /// counts outside 2..=8, a selection block or top-k that disagrees, NVFP4
    /// selection forms, and a non-finite or non-positive selection scale.
    pub fn validate(&self) -> Result<(), Error> {
        let attention_width = self
            .heads
            .checked_mul(self.head_dim)
            .ok_or(Error::BadMaxwellComponents)?;
        if self.hidden == 0
            || self.heads == 0
            || self.head_dim == 0
            || attention_width != self.hidden
            || self.experts == 0
            || self.experts > 4096
            || self.topk == 0
            || self.topk > self.experts
            || self.expert_width == 0
            || self.streams < 2
            || self.streams > 8
            || self.block_tokens == 0
            || self.selection.block != self.block_tokens
            || self.selection.topk == 0
            || self.selection.key_heads == 0
            || self.selection.keys_nvfp4.is_some()
            || self.selection.queries_nvfp4.is_some()
            || self.selection.summary_nvfp4.is_some()
            || !self.selection.scale.is_finite()
            || self.selection.scale <= 0.0
        {
            return Err(Error::BadMaxwellComponents);
        }
        let experts = self
            .experts
            .checked_mul(self.expert_width)
            .ok_or(Error::BadMaxwellComponents)?;
        let wide = self
            .hidden
            .checked_mul(self.streams)
            .ok_or(Error::BadMaxwellComponents)?;
        let mixes = self.streams * (self.streams + 2);
        for (a, b) in [
            (self.hidden, self.hidden),
            (experts, self.hidden),
            (wide, mixes),
        ] {
            let elements = a.checked_mul(b).ok_or(Error::BadMaxwellComponents)?;
            let _ = elements.checked_mul(4).ok_or(Error::BadMaxwellComponents)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Components {
        Components {
            hidden: 2,
            heads: 1,
            head_dim: 2,
            experts: 4,
            topk: 2,
            expert_width: 3,
            streams: 2,
            block_tokens: 2,
            selection: Policy {
                topk: 4,
                block: 2,
                ..Policy::default()
            },
        }
    }

    #[test]
    fn maxwell_component_contract_does_not_assume_a_checkpoint_schema() {
        // upstream families/maxwell/host_test.zig:6
        let c = sample();
        c.validate().unwrap();
        let mut broken = c.clone();
        broken.topk = 5;
        assert_eq!(broken.validate(), Err(Error::BadMaxwellComponents));
        broken = c.clone();
        broken.selection.block = 4;
        assert_eq!(broken.validate(), Err(Error::BadMaxwellComponents));
        let router = crate::loader::shape(&c, crate::loader::Role::Router).unwrap();
        assert_eq!(router.slice(), &[4, 2]);

        // port-added: every validation gate and the named refusal
        let mut bad = c.clone();
        bad.heads = 2;
        assert_eq!(bad.validate(), Err(Error::BadMaxwellComponents));
        let mut bad = c.clone();
        bad.experts = 4097;
        assert_eq!(bad.validate(), Err(Error::BadMaxwellComponents));
        let mut bad = c.clone();
        bad.streams = 1;
        assert_eq!(bad.validate(), Err(Error::BadMaxwellComponents));
        let mut bad = c.clone();
        bad.streams = 9;
        assert_eq!(bad.validate(), Err(Error::BadMaxwellComponents));
        let mut bad = c.clone();
        bad.selection.topk = 0;
        assert_eq!(bad.validate(), Err(Error::BadMaxwellComponents));
        let mut bad = c.clone();
        bad.selection.scale = f64::NAN;
        assert_eq!(bad.validate(), Err(Error::BadMaxwellComponents));
        let mut bad = c.clone();
        bad.selection.scale = 0.0;
        assert_eq!(bad.validate(), Err(Error::BadMaxwellComponents));
        let mut bad = c.clone();
        bad.selection.key_heads = 0;
        assert_eq!(bad.validate(), Err(Error::BadMaxwellComponents));
        let mut bad = c.clone();
        bad.selection.keys_nvfp4 = Some(tensorfold_core::nvfp4_store::Format::default());
        assert_eq!(bad.validate(), Err(Error::BadMaxwellComponents));
        let mut bad = c.clone();
        bad.experts = usize::MAX;
        bad.expert_width = 2;
        assert_eq!(bad.validate(), Err(Error::BadMaxwellComponents));
        let mut bad = c.clone();
        bad.hidden = usize::MAX;
        bad.heads = usize::MAX;
        bad.head_dim = 1;
        assert_eq!(bad.validate(), Err(Error::BadMaxwellComponents));
        assert_eq!(Error::BadMaxwellComponents.name(), "BadMaxwellComponents");
    }
}
