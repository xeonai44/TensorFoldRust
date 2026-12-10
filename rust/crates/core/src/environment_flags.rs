//! Which scopes a startup checks: each backend or feature switch the server
//! or a family entry point turns on.
//!
//! Port of `zig/src/platform/environment_flags.zig` (49 lines).

use crate::environment::{Rule, Scope};

/// The switches a startup check includes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Flags {
    pub cuda: bool,
    pub metal: bool,
    pub xpu: bool,
    pub slide: bool,
    pub hooks: bool,
    pub dsv41: bool,
    pub gemma4: bool,
    pub drama3: bool,
    pub glm: bool,
    pub flashnext: bool,
    pub nemotron: bool,
    pub minimax_m3: bool,
    pub chat: bool,
    pub hub: bool,
    pub device: Option<u32>,
    pub segments: Option<u32>,
    pub carveout: bool,
    /// --parallel named: TENSORFOLD_PARALLEL then stays out of the way.
    pub parallel_named: bool,
}

impl Flags {
    /// Whether the scope is checked (environment_flags.zig:24 includes).
    pub fn includes(&self, scope: Scope) -> bool {
        match scope {
            Scope::Common => true,
            Scope::Cuda => self.cuda,
            Scope::Metal => self.metal,
            Scope::Xpu => self.xpu,
            Scope::Slide => self.slide,
            Scope::Hooks => self.hooks,
            Scope::Dsv41 => self.dsv41,
            Scope::Gemma4 => self.gemma4,
            Scope::Drama3 => self.drama3,
            Scope::Glm => self.glm,
            Scope::Flashnext => self.flashnext,
            Scope::Nemotron => self.nemotron,
            Scope::MinimaxM3 => self.minimax_m3,
            Scope::Chat => self.chat,
            Scope::Hub => self.hub,
        }
    }

    /// Whether the row's scope (or its second one) is checked
    /// (environment_flags.zig:44 includesRule).
    pub fn includes_rule(&self, r: &Rule) -> bool {
        self.includes(r.scope) || r.also.is_some_and(|s| self.includes(s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_common_scope_is_always_checked_and_a_second_scope_follows_its_switch() {
        let flags = Flags::default();
        assert!(flags.includes(Scope::Common));
        assert!(!flags.includes(Scope::Metal));
        let metal = Flags {
            metal: true,
            ..Flags::default()
        };
        assert!(metal.includes(Scope::Metal));
        let r = Rule {
            scope: Scope::Cuda,
            also: Some(Scope::Metal),
            ..Rule::DEFAULT
        };
        assert!(metal.includes_rule(&r));
        assert!(!flags.includes_rule(&r));
    }
}
