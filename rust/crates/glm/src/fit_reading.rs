//! Checked host conversion of supplied OS counters; this module never calls
//! an OS probe.
//!
//! Port of `zig/src/families/glm/fit_reading.zig` (89 lines).

use crate::load_fit::{Error as FitError, Room, Snapshot};

/// Why a reading was refused (upstream's error set plus `load_fit`'s).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoMemoryReading,
    BadMemoryReading,
    StaleMemoryReading,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NoMemoryReading => "NoMemoryReading",
            Error::BadMemoryReading => "BadMemoryReading",
            Error::StaleMemoryReading => "StaleMemoryReading",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

impl From<FitError> for Error {
    fn from(e: FitError) -> Error {
        match e {
            FitError::NoMemoryReading => Error::NoMemoryReading,
            FitError::BadMemoryReading => Error::BadMemoryReading,
            FitError::StaleMemoryReading => Error::StaleMemoryReading,
            FitError::Overflow => Error::Overflow,
            // Room::from only returns the reading variants and the caller has
            // already checked the rest; keep the closest reading refusal.
            _ => Error::BadMemoryReading,
        }
    }
}

/// The sysctl adapter must retain the returned width; failed and partial
/// reads never become a counter.
///
/// Upstream: `fit_reading.zig:8  pub fn counter`.
///
/// # Errors
/// [`Error::BadMemoryReading`] for any length but four or eight bytes.
pub fn counter(bytes: &[u8]) -> Result<u64, Error> {
    match bytes.len() {
        4 => Ok(u64::from(u32::from_ne_bytes(
            bytes.try_into().expect("4 bytes"),
        ))),
        8 => Ok(u64::from_ne_bytes(bytes.try_into().expect("8 bytes"))),
        _ => Err(Error::BadMemoryReading),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Input {
    pub ram: Option<u64>,
    pub working_set: Option<u64>,
    pub footprint: Option<u64>,
    pub free_pages: Option<u64>,
    pub page_size: Option<u64>,
    pub load_limit: u64,
    pub read_floor: u64,
    pub started_ns: u64,
    pub finished_ns: u64,
}

/// Both the probe duration and the age at use are bounded by the same
/// caller-selected monotonic interval.
///
/// Upstream: `fit_reading.zig:35  pub fn snapshot`.
///
/// # Errors
/// [`Error::BadMemoryReading`] for reversed or invalid units,
/// [`Error::StaleMemoryReading`] past `max_age_ns`, [`Error::NoMemoryReading`]
/// for a missing reading and [`Error::Overflow`] for an overflowing page
/// product.
pub fn snapshot(input: Input, now_ns: u64, max_age_ns: u64) -> Result<Snapshot, Error> {
    if max_age_ns == 0
        || input.finished_ns < input.started_ns
        || now_ns < input.finished_ns
    {
        return Err(Error::BadMemoryReading);
    }
    if input.finished_ns - input.started_ns > max_age_ns
        || now_ns - input.started_ns > max_age_ns
    {
        return Err(Error::StaleMemoryReading);
    }
    let pages = input.free_pages.ok_or(Error::NoMemoryReading)?;
    let page = input.page_size.ok_or(Error::NoMemoryReading)?;
    if page == 0 || !page.is_power_of_two() {
        return Err(Error::BadMemoryReading);
    }
    let free = pages.checked_mul(page).ok_or(Error::Overflow)?;
    let value = Snapshot {
        ram: input.ram,
        working_set: input.working_set,
        footprint: input.footprint,
        available: Some(free),
        load_limit: input.load_limit,
        read_floor: input.read_floor,
    };
    let _ = Room::from(value)?;
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Input {
        Input {
            ram: Some(128 << 30),
            working_set: Some(100 << 30),
            footprint: Some(10 << 30),
            free_pages: Some(1 << 20),
            page_size: Some(16384),
            load_limit: 90 << 30,
            read_floor: 8 << 30,
            started_ns: 10,
            finished_ns: 12,
        }
    }

    /// Mirrors fit_reading.zig:71.
    #[test]
    fn fit_os_counters_accept_only_complete_four_or_eight_byte_native_endian_values() {
        let four: u32 = 12345;
        let eight: u64 = 0x1_0000_0001;
        assert_eq!(counter(&four.to_ne_bytes()), Ok(u64::from(four)));
        assert_eq!(counter(&eight.to_ne_bytes()), Ok(eight));
        assert_eq!(counter(&[]), Err(Error::BadMemoryReading));
        assert_eq!(counter(&[1, 2, 3]), Err(Error::BadMemoryReading));
        assert_eq!(counter(&[1, 2, 3, 4, 5]), Err(Error::BadMemoryReading));
    }

    /// Mirrors fit_reading.zig:80.
    #[test]
    fn fit_reading_converts_pages_once_and_keeps_the_family_limit_and_footprint() {
        let s = snapshot(sample(), 15, 5).unwrap();
        assert_eq!(Some(16 << 30), s.available);
        assert_eq!(90 << 30, s.load_limit);
        assert_eq!(8 << 30, Room::from(s).unwrap().additional);
    }

    /// Mirrors fit_reading.zig:88.
    #[test]
    fn fit_reading_rejects_failed_probes_invalid_units_and_multiplication_overflow() {
        let mut input = sample();
        input.free_pages = None;
        assert_eq!(snapshot(input, 15, 5), Err(Error::NoMemoryReading));
        input = sample();
        input.page_size = Some(3);
        assert_eq!(snapshot(input, 15, 5), Err(Error::BadMemoryReading));
        input.page_size = Some(0);
        assert_eq!(snapshot(input, 15, 5), Err(Error::BadMemoryReading));
        input.page_size = Some(16384);
        input.free_pages = Some(u64::MAX);
        assert_eq!(snapshot(input, 15, 5), Err(Error::Overflow));
        input = sample();
        input.ram = None;
        assert_eq!(snapshot(input, 15, 5), Err(Error::NoMemoryReading));
    }

    /// Mirrors fit_reading.zig:99.
    #[test]
    fn fit_reading_refuses_stale_slow_and_reversed_clocks_rather_than_reusing_free_memory() {
        let input = sample();
        assert_eq!(snapshot(input, 16, 5), Err(Error::StaleMemoryReading));
        assert_eq!(snapshot(input, 15, 1), Err(Error::StaleMemoryReading));
        assert_eq!(snapshot(input, 11, 5), Err(Error::BadMemoryReading));
        assert_eq!(snapshot(input, 15, 0), Err(Error::BadMemoryReading));
        let mut reversed = input;
        reversed.finished_ns = 9;
        assert_eq!(snapshot(reversed, 15, 5), Err(Error::BadMemoryReading));
    }
}
