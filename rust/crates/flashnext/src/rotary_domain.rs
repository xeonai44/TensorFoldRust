//! The complete finite scalar domain of the six Flash Next contract roles.
//!
//! Port of `zig/src/families/flashnext/rotary_domain.zig` (35 lines).

use crate::rotary_config;
use crate::window_config;

/// The contract's rotary roles (upstream rotary_domain.zig:4 Role).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Mrope,
    Target,
    Mtp,
    Pooled,
    Absolute,
    Positioned,
}

/// The table's mode (upstream rotary_domain.zig:5 Mode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Normal,
    Yarn,
}

/// The largest admitted position.
pub const MAXIMUM: usize = window_config::MAXIMUM;
/// The chunk cases the contract sweeps.
pub const CHUNK_CASES: u64 = 65536;

/// One scalar of the domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point {
    pub position: u32,
    pub index: u32,
    pub axis: u32,
}

/// The position step of a role (4 for the pooled and absolute ones, else 1)
/// (upstream rotary_domain.zig:10 stride).
pub fn stride(role: Role) -> u32 {
    if role == Role::Pooled || role == Role::Absolute {
        4
    } else {
        1
    }
}

/// The role's domain size (upstream rotary_domain.zig:14 count).
pub fn count(role: Role) -> u64 {
    (MAXIMUM as u64 / stride(role) as u64) * 32
}

/// The point at a linear index: its position, the rotary index, and the M-RoPE axis
/// (upstream rotary_domain.zig:18 point).
pub fn point(role: Role, linear: u64) -> Point {
    let i = (linear % 32) as u32;
    Point {
        position: ((linear / 32) * stride(role) as u64) as u32,
        index: i,
        axis: if role != Role::Mrope && role != Role::Positioned {
            0
        } else if i % 3 == 1 && i < 33 {
            1
        } else if i % 3 == 2 && i < 30 {
            2
        } else {
            0
        },
    }
}

/// The table of a mode: log2 base 23.253496170043945 (the trained shape), YaRN factor 4 or none
/// (upstream rotary_domain.zig:24 table).
pub fn table(mode: Mode) -> [f32; rotary_config::WORDS] {
    rotary_config::table(
        23.253_496_f32, // log2(1e7), the trained base
        if mode == Mode::Yarn { 4.0 } else { 0.0 },
        window_config::TRAINED,
    )
}

/// The mode a recorded table is (byte for byte), or the refusal
/// (upstream rotary_domain.zig:28 modeOf).
pub fn mode_of(values: &[f32]) -> Result<Mode, UnrecordedRotaryTable> {
    for mode in [Mode::Normal, Mode::Yarn] {
        let wanted = table(mode);
        let bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(wanted.as_ptr() as *const u8, wanted.len() * 4) };
        let got: &[u8] =
            unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 4) };
        if bytes == got {
            return Ok(mode);
        }
    }
    Err(UnrecordedRotaryTable)
}

/// A table that is neither recorded mode (upstream's `error.UnrecordedRotaryTable`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnrecordedRotaryTable;

impl std::fmt::Display for UnrecordedRotaryTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnrecordedRotaryTable")
    }
}

impl std::error::Error for UnrecordedRotaryTable {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_domain_counts_and_points_by_role() {
        assert_eq!(stride(Role::Target), 1);
        assert_eq!(stride(Role::Pooled), 4);
        assert_eq!(count(Role::Target), MAXIMUM as u64 * 32);
        assert_eq!(count(Role::Absolute), MAXIMUM as u64 / 4 * 32);
        // the point at linear 33: position 1, index 1, axis 1 for mrope
        assert_eq!(point(Role::Mrope, 33), Point { position: 1, index: 1, axis: 1 });
        assert_eq!(point(Role::Target, 33).axis, 0);
        assert_eq!(point(Role::Pooled, 32).position, 4);
        // the tables round-trip through their modes
        assert_eq!(mode_of(&table(Mode::Normal)), Ok(Mode::Normal));
        assert_eq!(mode_of(&table(Mode::Yarn)), Ok(Mode::Yarn));
        let mut wrong = table(Mode::Normal);
        wrong[7] += 1.0;
        assert_eq!(mode_of(&wrong), Err(UnrecordedRotaryTable));
    }

    /// Mirrors `zig/rotary_sweep_tests.zig:58`: an exact table identity
    /// rejects a one-ulp mutation.
    #[test]
    fn rotary_sweep_exact_table_identity_rejects_a_one_ulp_mutation() {
        for mode in [Mode::Normal, Mode::Yarn] {
            let mut table = table(mode);
            assert_eq!(mode, mode_of(&table).unwrap());
            let bits = table[12].to_bits();
            table[12] = f32::from_bits(bits + 1);
            assert_eq!(Err(UnrecordedRotaryTable), mode_of(&table));
        }
    }

    /// Mirrors `zig/rotary_sweep_tests.zig:7`: Cartesian enumeration covers
    /// every position, frequency, image axis and pooled endpoint.
    #[test]
    fn rotary_sweep_cartesian_enumeration_covers_every_position_frequency_image_axis_and_pooled_endpoint(
    ) {
        let mut total: u64 = 0;
        for role in [
            Role::Mrope,
            Role::Target,
            Role::Mtp,
            Role::Pooled,
            Role::Absolute,
            Role::Positioned,
        ] {
            let n = count(role);
            assert_eq!(
                if stride(role) == 4 { 512 } else { 2048 },
                n % CHUNK_CASES
            );
            assert_eq!(MAXIMUM as u64 / u64::from(stride(role)), n / 32);
            let mut linear: u64 = 0;
            let mut axes = [0usize; 3];
            for i in 0..32 {
                axes[point(role, i).axis as usize] += 1;
            }
            if role == Role::Mrope || role == Role::Positioned {
                assert_eq!([11, 11, 10], axes);
            }
            while linear < n {
                let first = point(role, linear);
                let last = point(role, linear + 31);
                assert_eq!(0, first.index);
                assert_eq!(31, last.index);
                assert_eq!(first.position, last.position);
                assert_eq!(linear / 32, u64::from(first.position / stride(role)));
                linear += 32;
            }
            assert_eq!(MAXIMUM as u32 - stride(role), point(role, n - 1).position);
            total += 2 * n;
        }
        assert_eq!(302_008_320, total);
    }
}
