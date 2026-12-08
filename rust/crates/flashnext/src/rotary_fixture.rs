//! Exact finite normalization fixtures, independent of position and keyed
//! by their original bytes.
//!
//! Port of `zig/src/families/flashnext/rotary_fixture.zig` (33 lines).

use crate::rotary_domain::Role;

/// One fixture: a width, a weight and the bf16 inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fixture {
    pub width: usize,
    pub weight: f32,
    pub input: [u16; 256],
}

/// fp32 to bf16 bits, ties to even (upstream rotary_fixture.zig:6 bf).
pub fn bf(value: f32) -> u16 {
    let bits = value.to_bits();
    (bits.wrapping_add(0x7fff).wrapping_add((bits >> 16) & 1) >> 16) as u16
}

/// bf16 bits to fp32.
pub fn from(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// The fixture kinds of a role: one for the pooled, absolute and positioned
/// roles, three otherwise (upstream rotary_fixture.zig:12 kinds).
pub fn kinds(role: Role) -> usize {
    if role == Role::Pooled || role == Role::Absolute || role == Role::Positioned {
        1
    } else {
        3
    }
}

/// The fixture of a role, kind and phase (upstream rotary_fixture.zig:15
/// make).
pub fn make(role: Role, kind: usize, phase: usize) -> Fixture {
    let pool = kinds(role) == 1;
    let mut result = Fixture {
        width: if pool || kind == 2 { 128 } else { 256 },
        weight: if pool || kind == 2 {
            1.25
        } else if kind == 1 {
            0.75
        } else {
            1.0
        },
        input: [0; 256],
    };
    for (d, h) in result.input[..result.width].iter_mut().enumerate() {
        let mut sum: f32 = 0.0;
        for k in 0..if pool { 4 } else { 1 } {
            sum += ((phase + d + k * 128) % 17) as f32 / 8.0 - 1.0;
        }
        *h = bf(sum * if pool { 0.25 } else { 1.0 });
    }
    result
}

/// Which (kind, phase) a recorded fixture is, if any (upstream
/// rotary_fixture.zig:26 match).
pub fn match_fixture(role: Role, width: usize, weight: u32, input: &[u16]) -> Option<usize> {
    for kind in 0..kinds(role) {
        for phase in 0..17 {
            let fixture = make(role, kind, phase);
            if fixture.width == width
                && fixture.weight.to_bits() == weight
                && fixture.input[..width] == *input
            {
                return Some(kind * 17 + phase);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_fixture_matches_itself_and_a_changed_byte_does_not() {
        for role in [Role::Mrope, Role::Target, Role::Mtp, Role::Pooled, Role::Absolute, Role::Positioned] {
            for kind in 0..kinds(role) {
                let f = make(role, kind, 5);
                assert_eq!(
                    match_fixture(role, f.width, f.weight.to_bits(), &f.input[..f.width]),
                    Some(kind * 17 + 5),
                    "{role:?} {kind}"
                );
                let mut changed = f.input;
                changed[0] ^= 1;
                assert_eq!(match_fixture(role, f.width, f.weight.to_bits(), &changed[..f.width]), None);
            }
        }
    }
}
