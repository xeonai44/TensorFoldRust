//! A complete, source-matched finite-domain receipt; absent deployments never
//! gain an inferred allowance.
//!
//! Port of `zig/src/families/flashnext/rotary_accuracy.zig` (141 lines):
//! [`oracle_sources`] (`:7`), [`Identity`] (`:14`), [`Maximum`] (`:31`) with
//! its [`Maximum::observe`] (`:37`) and [`ulp`] (`:52`), [`Norm`] (`:59`),
//! [`Row`] (`:66`) and [`Receipt`] (`:82`) with [`Receipt::validate`] (`:88`)
//! and [`Receipt::find`] (`:133`).
//!
//! Labelled adaptations: Zig's borrowed `[]const u8` identity text and
//! `[]const Norm` row slices become owned `String`/`Vec<Norm>` (a receipt owns
//! its rows), and Zig's default `oracle = builtin.zig_version_string` becomes
//! `DEFAULT_ORACLE` (Rust exposes no compile-time rustc version string, so
//! `RUSTC_VERSION` overrides the `"rustc"` fallback). `oracle_sources()` hashes
//! the ported Rust oracle sources; upstream's separate `metal/library.zig` and
//! `metal/types.zig` both live in `crates/metal/src/library.rs`.
//!
//! Device-bound deployment identity capture (`zig/tests/contract/rotary_deployment.zig`)
//! and the Metal probe callers (`metal_flashnext`, `metal_flashnext_pool`) are
//! not part of this host module; port-added walks cover `find`, all validation
//! refusals, the identity defaults and the source digest without a GPU.

use sha2::{Digest, Sha256};

use crate::rotary_config;
use crate::rotary_domain::{self, Mode, Role};
use crate::rotary_fixture;

/// The receipt schema version (upstream `rotary_accuracy.zig:6  schema`).
pub const SCHEMA: u32 = 1;

/// The default math identity string (upstream `Identity.math` default).
pub const DEFAULT_MATH: &str = "safe/fast-functions/explicit-precise-rotary";

/// Port adaptation of upstream's `builtin.zig_version_string` default.
pub const DEFAULT_ORACLE: &str = match option_env!("RUSTC_VERSION") {
    Some(version) => version,
    None => "rustc",
};

/// The ported oracle source files hashed by [`oracle_sources`].
///
/// Upstream `rotary_accuracy.zig:9` hashes `rotary_accuracy.zig`,
/// `rotary_domain.zig`, `rotary_fixture.zig`, `rotary_interval.zig`,
/// `rotary_config.zig`, `window_config.zig`, `vision_contract.zig`,
/// `metal/library.zig` and `metal/types.zig`; the Rust port has eight files
/// because its `metal/library.rs` carries both Metal source modules.
const ORACLE_SOURCES: [&[u8]; 8] = [
    include_bytes!("rotary_accuracy.rs"),
    include_bytes!("rotary_domain.rs"),
    include_bytes!("rotary_fixture.rs"),
    include_bytes!("rotary_interval.rs"),
    include_bytes!("rotary_config.rs"),
    include_bytes!("window_config.rs"),
    include_bytes!("vision_contract.rs"),
    include_bytes!("../../metal/src/library.rs"),
];

/// SHA-256 over the ported oracle sources.
///
/// Upstream: `rotary_accuracy.zig:7  pub fn oracleSources`.
#[must_use]
pub fn oracle_sources() -> [u8; 32] {
    let mut hash = Sha256::new();
    for bytes in ORACLE_SOURCES {
        hash.update(bytes);
    }
    hash.finalize().into()
}

/// The compiler, OS, device and source identity a receipt is checked against.
///
/// Upstream: `rotary_accuracy.zig:14  pub const Identity`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identity {
    pub compiler_service: String,
    pub compiler_framework: String,
    pub compiler_deployment: [u8; 64],
    pub os_version: String,
    pub os_build: String,
    pub device_name: String,
    pub device_generation: u32,
    pub language: usize,
    pub math_mode: u32,
    pub math_functions: u32,
    pub math: String,
    pub oracle: String,
    pub sources: [[u8; 64]; 5],
    pub oracle_sources: [u8; 64],
}

impl Default for Identity {
    /// Upstream's field defaults: `math` and `oracle` are filled, all other
    /// fields still have to be recorded by a deployment.
    fn default() -> Self {
        Identity {
            compiler_service: String::new(),
            compiler_framework: String::new(),
            compiler_deployment: [0; 64],
            os_version: String::new(),
            os_build: String::new(),
            device_name: String::new(),
            device_generation: 0,
            language: 0,
            math_mode: 0,
            math_functions: 0,
            math: DEFAULT_MATH.to_string(),
            oracle: DEFAULT_ORACLE.to_string(),
            sources: [[0; 64]; 5],
            oracle_sources: [0; 64],
        }
    }
}

/// One measured witness of an extremum.
///
/// Upstream: `rotary_accuracy.zig:30  pub const Witness`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Witness {
    pub linear: u64,
    pub got: u32,
    pub reference: f64,
}

/// The measured scalar extrema and the witness of each extremum.
///
/// Upstream: `rotary_accuracy.zig:31  pub const Maximum`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Maximum {
    pub absolute: f64,
    pub ulps: f64,
    pub absolute_at: Witness,
    pub ulps_at: Witness,
}

impl Maximum {
    /// Observe one comparison, updating the absolute and ULP extrema.
    ///
    /// Upstream: `rotary_accuracy.zig:37  pub fn observe`.
    ///
    /// # Errors
    /// [`Error::NonfiniteRotarySweep`] when `got` or `reference` is not finite.
    pub fn observe(&mut self, linear: u64, got: f32, reference: f64) -> Result<(), Error> {
        if !got.is_finite() || !reference.is_finite() {
            return Err(Error::NonfiniteRotarySweep);
        }
        let absolute = (f64::from(got) - reference).abs();
        let ulps = absolute / ulp(reference);
        let at = Witness {
            linear,
            got: got.to_bits(),
            reference,
        };
        if linear == 0 || absolute > self.absolute {
            self.absolute = absolute;
            self.absolute_at = at;
        }
        if linear == 0 || ulps > self.ulps {
            self.ulps = ulps;
            self.ulps_at = at;
        }
        Ok(())
    }
}

/// The unit of one fp32 ULP at `value`'s binade.
///
/// Upstream: `rotary_accuracy.zig:52  pub fn ulp`.
#[must_use]
pub fn ulp(value: f64) -> f64 {
    let magnitude = value.abs();
    if magnitude < f64::from_bits(0x3810_0000_0000_0000) {
        // 0x1p-126
        return f64::from_bits(0x36a0_0000_0000_0000); // 0x1p-149
    }
    let bits = magnitude.to_bits();
    let exponent = (bits >> 52) & 2047;
    f64::from_bits((exponent - 23) << 52)
}

/// A recorded normalization fixture and its outputs.
///
/// Upstream: `rotary_accuracy.zig:59  pub const Norm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Norm {
    pub width: usize,
    pub weight: u32,
    pub epsilon: u32,
    pub input: [u16; 256],
    pub output: [u16; 256],
}

impl Default for Norm {
    fn default() -> Self {
        Norm {
            width: 0,
            weight: 0,
            epsilon: 0,
            input: [0; 256],
            output: [0; 256],
        }
    }
}

/// A recorded receipt row for one role and mode.
///
/// Upstream: `rotary_accuracy.zig:66  pub const Row`.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub role: Role,
    pub mode: Mode,
    pub cases: u64,
    pub exp2_cases: u64,
    pub axis_cases: [u64; 3],
    pub table_bits: [u32; rotary_config::WORDS],
    pub frequency_bits: [u32; 32],
    pub exp2: Maximum,
    pub phase: Maximum,
    pub cosine: Maximum,
    pub sine: Maximum,
    pub coefficient_cosine: Maximum,
    pub coefficient_sine: Maximum,
    pub normalization: Vec<Norm>,
}

/// Why a receipt or a pointwise comparison was refused (upstream error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    IncompleteRotarySweep,
    UnrecordedRotaryCompiler,
    UnrecordedRotaryTable,
    InvalidRotaryReceipt,
    UnrecordedRotaryFixture,
    NonfiniteRotarySweep,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::IncompleteRotarySweep => "IncompleteRotarySweep",
            Error::UnrecordedRotaryCompiler => "UnrecordedRotaryCompiler",
            Error::UnrecordedRotaryTable => "UnrecordedRotaryTable",
            Error::InvalidRotaryReceipt => "InvalidRotaryReceipt",
            Error::UnrecordedRotaryFixture => "UnrecordedRotaryFixture",
            Error::NonfiniteRotarySweep => "NonfiniteRotarySweep",
        })
    }
}

impl std::error::Error for Error {}

/// A complete, source-matched finite-domain receipt.
///
/// Upstream: `rotary_accuracy.zig:82  pub const Receipt`.
#[derive(Clone, Debug, PartialEq)]
pub struct Receipt {
    pub version: u32,
    pub complete: bool,
    pub identity: Identity,
    pub rows: Vec<Row>,
}

impl Default for Receipt {
    fn default() -> Self {
        Receipt {
            version: SCHEMA,
            complete: false,
            identity: Identity::default(),
            rows: Vec::new(),
        }
    }
}

fn role_index(role: Role) -> usize {
    match role {
        Role::Mrope => 0,
        Role::Target => 1,
        Role::Mtp => 2,
        Role::Pooled => 3,
        Role::Absolute => 4,
        Role::Positioned => 5,
    }
}

fn mode_index(mode: Mode) -> usize {
    match mode {
        Mode::Normal => 0,
        Mode::Yarn => 1,
    }
}

fn recorded(identity: &str, receipt: &str) -> bool {
    !identity.is_empty() && identity == receipt
}

fn valid_maximum(m: Maximum, cases: u64) -> bool {
    m.absolute >= 0.0
        && m.ulps >= 0.0
        && m.absolute.is_finite()
        && m.ulps.is_finite()
        && m.absolute_at.linear < cases
        && m.ulps_at.linear < cases
}

impl Receipt {
    /// Check the receipt covers the complete finite domain for the identity.
    ///
    /// Upstream: `rotary_accuracy.zig:88  pub fn validate`.
    ///
    /// # Errors
    /// [`Error::IncompleteRotarySweep`], [`Error::UnrecordedRotaryCompiler`],
    /// [`Error::UnrecordedRotaryTable`], [`Error::InvalidRotaryReceipt`] or
    /// [`Error::UnrecordedRotaryFixture`] at the first missing or invalid
    /// record.
    pub fn validate(&self, identity: &Identity) -> Result<(), Error> {
        if self.version != SCHEMA || !self.complete || self.rows.len() != 12 {
            return Err(Error::IncompleteRotarySweep);
        }
        if !recorded(&identity.compiler_service, &self.identity.compiler_service)
            || !recorded(&identity.compiler_framework, &self.identity.compiler_framework)
            || !recorded(&identity.os_version, &self.identity.os_version)
            || !recorded(&identity.os_build, &self.identity.os_build)
            || !recorded(&identity.device_name, &self.identity.device_name)
            || !recorded(&identity.math, &self.identity.math)
            || !recorded(&identity.oracle, &self.identity.oracle)
        {
            return Err(Error::UnrecordedRotaryCompiler);
        }
        if self.identity.language != identity.language
            || self.identity.math_mode != identity.math_mode
            || self.identity.math_functions != identity.math_functions
            || self.identity.device_generation != identity.device_generation
            || self.identity.compiler_deployment != identity.compiler_deployment
            || self.identity.oracle_sources != identity.oracle_sources
            || self.identity.sources != identity.sources
        {
            return Err(Error::UnrecordedRotaryCompiler);
        }
        let mut seen = [[false; 2]; 6];
        for row in &self.rows {
            let slot = &mut seen[role_index(row.role)][mode_index(row.mode)];
            if *slot || row.cases != rotary_domain::count(row.role) {
                return Err(Error::IncompleteRotarySweep);
            }
            let exp2_cases = if row.mode == Mode::Normal {
                row.cases
            } else {
                0
            };
            if row.exp2_cases != exp2_cases {
                return Err(Error::IncompleteRotarySweep);
            }
            *slot = true;
            let axes: [u64; 3] = if row.role == Role::Mrope || row.role == Role::Positioned {
                [
                    rotary_domain::MAXIMUM as u64 * 11,
                    rotary_domain::MAXIMUM as u64 * 11,
                    rotary_domain::MAXIMUM as u64 * 10,
                ]
            } else {
                [row.cases, 0, 0]
            };
            if row.axis_cases != axes {
                return Err(Error::IncompleteRotarySweep);
            }
            let stored = rotary_domain::table(row.mode);
            for (&bits, &value) in row.table_bits.iter().zip(stored.iter()) {
                if bits != value.to_bits() {
                    return Err(Error::UnrecordedRotaryTable);
                }
            }
            let wanted = rotary_fixture::kinds(row.role) * 17;
            if row.normalization.len() != wanted {
                return Err(Error::IncompleteRotarySweep);
            }
            let mut norm_seen = [false; 51];
            for n in &row.normalization {
                if (n.width != 128 && n.width != 256)
                    || n.epsilon != 1e-5f32.to_bits()
                {
                    return Err(Error::InvalidRotaryReceipt);
                }
                let at = rotary_fixture::match_fixture(
                    row.role,
                    n.width,
                    n.weight,
                    &n.input[..n.width],
                )
                .ok_or(Error::UnrecordedRotaryFixture)?;
                if norm_seen[at] {
                    return Err(Error::IncompleteRotarySweep);
                }
                norm_seen[at] = true;
                for &bits in &n.output[..n.width] {
                    if (bits & 0x7f80) == 0x7f80 {
                        return Err(Error::InvalidRotaryReceipt);
                    }
                }
            }
            for &bits in &row.frequency_bits {
                let frequency = f32::from_bits(bits);
                if !(frequency > 0.0 && frequency.is_finite()) {
                    return Err(Error::InvalidRotaryReceipt);
                }
            }
            if row.mode == Mode::Yarn {
                let table = rotary_domain::table(Mode::Yarn);
                for (&bits, &value) in row.frequency_bits.iter().zip(table[3..35].iter()) {
                    if bits != value.to_bits() {
                        return Err(Error::UnrecordedRotaryTable);
                    }
                }
            }
            for m in [
                row.exp2,
                row.phase,
                row.cosine,
                row.sine,
                row.coefficient_cosine,
                row.coefficient_sine,
            ] {
                if !valid_maximum(m, row.cases) {
                    return Err(Error::InvalidRotaryReceipt);
                }
            }
        }
        Ok(())
    }

    /// Find the row of a role for the exact recorded rotary table.
    ///
    /// Upstream: `rotary_accuracy.zig:133  pub fn find`.
    ///
    /// # Errors
    /// [`Error::UnrecordedRotaryTable`] or [`Error::IncompleteRotarySweep`].
    pub fn find(&self, role: Role, rotary: &[f32]) -> Result<&Row, Error> {
        let mode =
            rotary_domain::mode_of(rotary).map_err(|_| Error::UnrecordedRotaryTable)?;
        for entry in &self.rows {
            if entry.role == role && entry.mode == mode {
                for (&bits, &value) in entry.table_bits.iter().zip(rotary.iter()) {
                    if bits != value.to_bits() {
                        return Err(Error::UnrecordedRotaryTable);
                    }
                }
                return Ok(entry);
            }
        }
        Err(Error::IncompleteRotarySweep)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rotary_interval::Interval;
    use crate::vision_contract::{normalized_rotation, Accum, Order};

    const ROLES: [Role; 6] = [
        Role::Mrope,
        Role::Target,
        Role::Mtp,
        Role::Pooled,
        Role::Absolute,
        Role::Positioned,
    ];
    const MODES: [Mode; 2] = [Mode::Normal, Mode::Yarn];

    /// Upstream `rotary_receipt_host_test.zig:6  Synthetic`.
    ///
    /// Labelled adaptation: upstream rows borrow slices of `norms`; the Rust
    /// receipt owns cloned `Vec<Norm>` copies (no self-referential borrow).
    struct Synthetic {
        norms: [[Norm; 51]; 6],
        rows: [Row; 12],
    }

    impl Synthetic {
        fn init() -> Self {
            let mut norms = [[Norm::default(); 51]; 6];
            for (ri, role) in ROLES.iter().enumerate() {
                for kind in 0..rotary_fixture::kinds(*role) {
                    for phase in 0..17 {
                        let x = rotary_fixture::make(*role, kind, phase);
                        let n = &mut norms[ri][kind * 17 + phase];
                        n.width = x.width;
                        n.weight = x.weight.to_bits();
                        n.epsilon = 1e-5f32.to_bits();
                        n.input = x.input;
                        let weights = [x.weight; 256];
                        let rotary = rotary_domain::table(Mode::Normal);
                        normalized_rotation(
                            &x.input[..x.width],
                            [0; 3],
                            &weights[..x.width],
                            1e-5,
                            &rotary,
                            Accum::F64,
                            Order::Sequential,
                            &mut n.output[..x.width],
                            None,
                        );
                    }
                }
            }
            let mut rows: [Row; 12] = std::array::from_fn(|_| Row {
                role: Role::Target,
                mode: Mode::Normal,
                cases: 0,
                exp2_cases: 0,
                axis_cases: [0; 3],
                table_bits: [0; rotary_config::WORDS],
                frequency_bits: [0; 32],
                exp2: Maximum::default(),
                phase: Maximum::default(),
                cosine: Maximum::default(),
                sine: Maximum::default(),
                coefficient_cosine: Maximum::default(),
                coefficient_sine: Maximum::default(),
                normalization: Vec::new(),
            });
            for (ri, role) in ROLES.iter().enumerate() {
                for (mi, mode) in MODES.iter().enumerate() {
                    let row = &mut rows[ri * 2 + mi];
                    *row = Row {
                        role: *role,
                        mode: *mode,
                        cases: rotary_domain::count(*role),
                        exp2_cases: 0,
                        axis_cases: [0; 3],
                        table_bits: [0; rotary_config::WORDS],
                        frequency_bits: [0; 32],
                        exp2: Maximum::default(),
                        phase: Maximum::default(),
                        cosine: Maximum {
                            absolute: f64::from_bits(0x3eb0_0000_0000_0000), // 0x1p-22
                            ulps: 4.0,
                            ..Maximum::default()
                        },
                        sine: Maximum {
                            absolute: f64::from_bits(0x3eb0_0000_0000_0000), // 0x1p-22
                            ulps: 4.0,
                            ..Maximum::default()
                        },
                        coefficient_cosine: Maximum::default(),
                        coefficient_sine: Maximum::default(),
                        normalization: norms[ri][..rotary_fixture::kinds(*role) * 17].to_vec(),
                    };
                    row.exp2_cases = if row.mode == Mode::Normal {
                        row.cases
                    } else {
                        0
                    };
                    row.axis_cases = if *role == Role::Mrope || *role == Role::Positioned {
                        [
                            rotary_domain::MAXIMUM as u64 * 11,
                            rotary_domain::MAXIMUM as u64 * 11,
                            rotary_domain::MAXIMUM as u64 * 10,
                        ]
                    } else {
                        [row.cases, 0, 0]
                    };
                    let table = rotary_domain::table(*mode);
                    for (bits, &value) in row.table_bits.iter_mut().zip(table.iter()) {
                        *bits = value.to_bits();
                    }
                    for (i, bits) in row.frequency_bits.iter_mut().enumerate() {
                        let exponent: f32 =
                            -(i as f32 / 32.0) * table[0];
                        let frequency: f32 = if *mode == Mode::Yarn {
                            table[3 + i]
                        } else {
                            (f64::from(exponent)).exp2() as f32
                        };
                        *bits = frequency.to_bits();
                    }
                }
            }
            Synthetic { norms, rows }
        }

        fn receipt(&self) -> Receipt {
            Receipt {
                version: SCHEMA,
                complete: true,
                identity: Identity {
                    compiler_service: "synthetic".to_string(),
                    compiler_framework: "synthetic".to_string(),
                    compiler_deployment: [b'0'; 64],
                    os_version: "test".to_string(),
                    os_build: "test".to_string(),
                    device_name: "synthetic GPU".to_string(),
                    device_generation: 15,
                    language: 4,
                    math_mode: 0,
                    math_functions: 0,
                    math: DEFAULT_MATH.to_string(),
                    oracle: DEFAULT_ORACLE.to_string(),
                    sources: [[b'0'; 64]; 5],
                    oracle_sources: [b'0'; 64],
                },
                rows: self.rows.to_vec(),
            }
        }
    }

    /// Mirrors `zig/rotary_receipt_host_test.zig:39`.
    #[test]
    fn rotary_sweep_unrecorded_compiler_os_source_and_partial_tables_refuse_before_numerical_use() {
        let synthetic = Synthetic::init();
        let mut r = synthetic.receipt();
        r.validate(&r.identity).unwrap();
        let mut changed = r.identity.clone();
        changed.compiler_service = "new compiler".to_string();
        assert_eq!(
            Err(Error::UnrecordedRotaryCompiler),
            r.validate(&changed)
        );
        changed = r.identity.clone();
        changed.os_build = "new build".to_string();
        assert_eq!(
            Err(Error::UnrecordedRotaryCompiler),
            r.validate(&changed)
        );
        changed = r.identity.clone();
        changed.sources[0][0] = b'1';
        assert_eq!(
            Err(Error::UnrecordedRotaryCompiler),
            r.validate(&changed)
        );
        changed = r.identity.clone();
        changed.oracle_sources[0] = b'1';
        assert_eq!(
            Err(Error::UnrecordedRotaryCompiler),
            r.validate(&changed)
        );
        changed = r.identity.clone();
        changed.math_functions = 1;
        assert_eq!(
            Err(Error::UnrecordedRotaryCompiler),
            r.validate(&changed)
        );
        r.complete = false;
        assert_eq!(
            Err(Error::IncompleteRotarySweep),
            r.validate(&r.identity)
        );
        r.complete = true;
        r.rows[0].cases -= 1;
        assert_eq!(
            Err(Error::IncompleteRotarySweep),
            r.validate(&r.identity)
        );
        r.rows[0].cases += 1;
        // Labelled adaptation: upstream mutates `synthetic.norms[0][1]` through
        // the row's borrowed normalization slice; Rust rows own their copies.
        let original = r.rows[0].normalization[1];
        r.rows[0].normalization[1] = r.rows[0].normalization[0];
        assert_eq!(
            Err(Error::IncompleteRotarySweep),
            r.validate(&r.identity)
        );
        r.rows[0].normalization[1] = original;
        r.validate(&r.identity).unwrap();
    }

    /// Mirrors `zig/rotary_receipt_host_test.zig:72`.
    #[test]
    fn rotary_sweep_measured_pointwise_intervals_cover_fp32_phase_and_each_contraction_while_rejecting_sign_flips(
    ) {
        let synthetic = Synthetic::init();
        let mut rejected_signs: usize = 0;
        for row in &synthetic.rows {
            let x = rotary_fixture::make(row.role, 0, 5);
            let weights = [x.weight; 256];
            let mut table = rotary_domain::table(row.mode);
            let mut intervals = [Interval { low: 0.0, high: 0.0 }; 256];
            crate::rotary_interval::normalized(
                row,
                &x.input[..x.width],
                [1_048_576; 3],
                &weights[..x.width],
                1e-5,
                &table,
                &mut intervals[..x.width],
            )
            .unwrap();
            let n = &synthetic.norms[role_index(row.role)][5];
            for d in 0..64 {
                let i = d % 32;
                let frequency = f32::from_bits(row.frequency_bits[i]);
                let angle: f32 = 1_048_576.0 * frequency;
                let scale: f32 = if row.mode == Mode::Yarn {
                    table[2]
                } else {
                    1.0
                };
                let co = (f64::from(angle).cos() as f32) * scale;
                let si = (f64::from(angle).sin() as f32) * scale;
                let left = rotary_fixture::from(n.output[d]);
                let right = rotary_fixture::from(n.output[if d < 32 { d + 32 } else { d - 32 }]);
                let point = crate::rotary_interval::rotation(
                    left,
                    right,
                    [co; 2],
                    [si; 2],
                    d >= 32,
                );
                assert!(
                    point.low >= intervals[d].low && point.high <= intervals[d].high,
                    "role {:?} dim {d}",
                    row.role
                );
                let flipped = -point.low;
                rejected_signs += usize::from(
                    flipped < intervals[d].low || flipped > intervals[d].high,
                );
            }
            table[12] = f32::from_bits(table[12].to_bits() + 1);
            assert_eq!(
                Err(crate::rotary_interval::IntervalError::UnrecordedRotaryTable),
                crate::rotary_interval::normalized(
                    row,
                    &x.input[..x.width],
                    [1_048_576; 3],
                    &weights[..x.width],
                    1e-5,
                    &table,
                    &mut intervals[..x.width],
                )
            );
        }
        assert!(rejected_signs > 0);
    }

    /// Mirrors `zig/rotary_sweep_tests.zig:68`.
    #[test]
    fn rotary_sweep_ulp_error_uses_the_reference_binade_and_records_distinct_extrema() {
        let below_one = f64::from_bits(1.0f64.to_bits() - 1);
        assert_eq!(f64::from_bits(0x3e70_0000_0000_0000), ulp(below_one)); // 0x1p-24
        assert_eq!(f64::from_bits(0x3e80_0000_0000_0000), ulp(1.0)); // 0x1p-23
        assert_eq!(
            f64::from_bits(0x36a0_0000_0000_0000),
            ulp(f64::from_bits(0x3810_0000_0000_0000))
        );
        assert_eq!(f64::from_bits(0x36a0_0000_0000_0000), ulp(0.0));
        let mut maximum = Maximum::default();
        // 1 + 2^-23 as f32 = 0x3f800001, one fp32 ulp above 1.0.
        maximum.observe(7, f32::from_bits(0x3f80_0001), 1.0).unwrap();
        assert_eq!(1.0, maximum.ulps);
        // 2^-30 + 2^-52 as f32 = 0x30800002, two fp32 ulps above 2^-30.
        maximum
            .observe(
                8,
                f32::from_bits(0x3080_0002),
                f64::from_bits(0x3e10_0000_0000_0000),
            )
            .unwrap();
        assert_eq!(2.0, maximum.ulps);
        assert_eq!(7, maximum.absolute_at.linear);
        assert_eq!(8, maximum.ulps_at.linear);
        assert_eq!(
            Err(Error::NonfiniteRotarySweep),
            maximum.observe(0, f32::NAN, 1.0)
        );
    }

    /// Port-added (upstream's receipt walk leaves the other identity, version
    /// and row-shape refusals untested): every unrecorded identity field and
    /// every incomplete axis/version/row layout refuses.
    #[test]
    fn receipt_validation_refuses_unrecorded_identity_and_incomplete_layouts() {
        let synthetic = Synthetic::init();
        let r = synthetic.receipt();
        r.validate(&r.identity).unwrap();

        let mut changed = r.identity.clone();
        changed.compiler_framework = "changed".to_string();
        assert_eq!(Err(Error::UnrecordedRotaryCompiler), r.validate(&changed));
        changed = r.identity.clone();
        changed.os_version = "changed".to_string();
        assert_eq!(Err(Error::UnrecordedRotaryCompiler), r.validate(&changed));
        changed = r.identity.clone();
        changed.device_name = "changed".to_string();
        assert_eq!(Err(Error::UnrecordedRotaryCompiler), r.validate(&changed));
        changed = r.identity.clone();
        changed.math = "changed".to_string();
        assert_eq!(Err(Error::UnrecordedRotaryCompiler), r.validate(&changed));
        changed = r.identity.clone();
        changed.oracle = "changed".to_string();
        assert_eq!(Err(Error::UnrecordedRotaryCompiler), r.validate(&changed));
        changed = r.identity.clone();
        changed.language += 1;
        assert_eq!(Err(Error::UnrecordedRotaryCompiler), r.validate(&changed));
        changed = r.identity.clone();
        changed.math_mode += 1;
        assert_eq!(Err(Error::UnrecordedRotaryCompiler), r.validate(&changed));
        changed = r.identity.clone();
        changed.device_generation += 1;
        assert_eq!(Err(Error::UnrecordedRotaryCompiler), r.validate(&changed));
        changed = r.identity.clone();
        changed.compiler_deployment[0] = b'1';
        assert_eq!(Err(Error::UnrecordedRotaryCompiler), r.validate(&changed));
        // An empty supplied identity field refuses even when the receipt is empty.
        let mut empty = r.identity.clone();
        empty.os_build.clear();
        assert_eq!(Err(Error::UnrecordedRotaryCompiler), r.validate(&empty));

        let mut wrong_version = r.clone();
        wrong_version.version = SCHEMA + 1;
        assert_eq!(
            Err(Error::IncompleteRotarySweep),
            wrong_version.validate(&r.identity)
        );
        let mut short = r.clone();
        short.rows.pop();
        assert_eq!(
            Err(Error::IncompleteRotarySweep),
            short.validate(&r.identity)
        );
        let mut duplicate = r.clone();
        duplicate.rows[1] = duplicate.rows[0].clone();
        assert_eq!(
            Err(Error::IncompleteRotarySweep),
            duplicate.validate(&r.identity)
        );
        let mut bad_exp2 = r.clone();
        bad_exp2.rows[0].exp2_cases += 1;
        assert_eq!(
            Err(Error::IncompleteRotarySweep),
            bad_exp2.validate(&r.identity)
        );
        let mut bad_axes = r.clone();
        bad_axes.rows[0].axis_cases[0] += 1;
        assert_eq!(
            Err(Error::IncompleteRotarySweep),
            bad_axes.validate(&r.identity)
        );
        let mut truncated_norms = r.clone();
        truncated_norms.rows[0].normalization.pop();
        assert_eq!(
            Err(Error::IncompleteRotarySweep),
            truncated_norms.validate(&r.identity)
        );
    }

    /// Port-added: every row table, normalization, frequency and maximum check.
    #[test]
    fn receipt_validation_refuses_unrecorded_tables_and_invalid_row_values() {
        let synthetic = Synthetic::init();
        let r = synthetic.receipt();
        r.validate(&r.identity).unwrap();

        let mut a = r.clone();
        a.rows[0].table_bits[3] ^= 1;
        assert_eq!(Err(Error::UnrecordedRotaryTable), a.validate(&r.identity));

        let mut a = r.clone();
        a.rows[0].normalization[0].width = 64;
        assert_eq!(Err(Error::InvalidRotaryReceipt), a.validate(&r.identity));

        let mut a = r.clone();
        a.rows[0].normalization[0].epsilon = 1e-4f32.to_bits();
        assert_eq!(Err(Error::InvalidRotaryReceipt), a.validate(&r.identity));

        let mut a = r.clone();
        a.rows[0].normalization[0].input[0] ^= 1;
        assert_eq!(
            Err(Error::UnrecordedRotaryFixture),
            a.validate(&r.identity)
        );

        let mut a = r.clone();
        let width = a.rows[0].normalization[0].width;
        a.rows[0].normalization[0].output[width - 1] = 0x7f80;
        assert_eq!(Err(Error::InvalidRotaryReceipt), a.validate(&r.identity));

        let mut a = r.clone();
        a.rows[0].frequency_bits[0] = 0.0f32.to_bits();
        assert_eq!(Err(Error::InvalidRotaryReceipt), a.validate(&r.identity));

        let mut a = r.clone();
        a.rows[0].frequency_bits[0] = f32::INFINITY.to_bits();
        assert_eq!(Err(Error::InvalidRotaryReceipt), a.validate(&r.identity));

        // Row 1 is role Mrope Yarn (created second for the first role).
        let mut a = r.clone();
        a.rows[1].frequency_bits[4] ^= 1;
        assert_eq!(Err(Error::UnrecordedRotaryTable), a.validate(&r.identity));

        let mut a = r.clone();
        a.rows[0].exp2.absolute = -1.0;
        assert_eq!(Err(Error::InvalidRotaryReceipt), a.validate(&r.identity));

        let mut a = r.clone();
        a.rows[0].phase.ulps = f64::NAN;
        assert_eq!(Err(Error::InvalidRotaryReceipt), a.validate(&r.identity));

        let mut a = r.clone();
        a.rows[0].sine.absolute = f64::INFINITY;
        assert_eq!(Err(Error::InvalidRotaryReceipt), a.validate(&r.identity));

        let mut a = r.clone();
        a.rows[0].coefficient_cosine.ulps = -0.5;
        assert_eq!(Err(Error::InvalidRotaryReceipt), a.validate(&r.identity));

        let mut a = r.clone();
        a.rows[0].coefficient_sine.absolute_at.linear = a.rows[0].cases;
        assert_eq!(Err(Error::InvalidRotaryReceipt), a.validate(&r.identity));

        let mut a = r.clone();
        a.rows[0].cosine.ulps_at.linear = a.rows[0].cases;
        assert_eq!(Err(Error::InvalidRotaryReceipt), a.validate(&r.identity));
    }

    /// Port-added (upstream has no host walk for `find`, which the Metal
    /// probes call): role/mode lookup and both table/membership refusals.
    #[test]
    fn receipt_find_selects_by_role_and_mode_and_refuses_unrecorded_tables() {
        let synthetic = Synthetic::init();
        let r = synthetic.receipt();
        let normal = rotary_domain::table(Mode::Normal);
        let yarn = rotary_domain::table(Mode::Yarn);
        let row = r.find(Role::Target, &normal).unwrap();
        assert_eq!(Role::Target, row.role);
        assert_eq!(Mode::Normal, row.mode);
        let row = r.find(Role::Positioned, &yarn).unwrap();
        assert_eq!(Role::Positioned, row.role);
        assert_eq!(Mode::Yarn, row.mode);

        let mut mutated = yarn;
        mutated[12] = f32::from_bits(mutated[12].to_bits() + 1);
        assert_eq!(
            Err(Error::UnrecordedRotaryTable),
            r.find(Role::Positioned, &mutated)
        );

        let mut bad_row = r.clone();
        bad_row.rows[0].table_bits[0] ^= 1;
        assert_eq!(
            Err(Error::UnrecordedRotaryTable),
            bad_row.find(Role::Mrope, &normal)
        );

        let mut absent = r.clone();
        absent.rows.retain(|row| !(row.role == Role::Mtp && row.mode == Mode::Yarn));
        assert_eq!(
            Err(Error::IncompleteRotarySweep),
            absent.find(Role::Mtp, &yarn)
        );
    }

    /// Port-added: the source digest is deterministic, and identity defaults
    /// match upstream's optional fields without standing in for a deployment.
    #[test]
    fn oracle_sources_and_identity_defaults_are_deterministic_and_fail_closed() {
        let digest = oracle_sources();
        assert_eq!(digest, oracle_sources());
        assert_ne!([0u8; 32], digest);
        assert_eq!(8, ORACLE_SOURCES.len());
        assert!(ORACLE_SOURCES[0].windows(7).any(|w| w == b"Receipt"));
        assert!(ORACLE_SOURCES[7].windows(14).any(|w| w == b"CompileOptions"));

        let identity = Identity::default();
        assert_eq!(DEFAULT_MATH, identity.math);
        assert_eq!(DEFAULT_ORACLE, identity.oracle);
        assert!(!identity.math.is_empty() && !identity.oracle.is_empty());
        let mut r = Synthetic::init().receipt();
        r.identity = identity.clone();
        assert_eq!(
            Err(Error::UnrecordedRotaryCompiler),
            r.validate(&identity)
        );
    }

    #[test]
    fn test_error_display_names_match_upstream_errors() {
        for (error, name) in [
            (Error::IncompleteRotarySweep, "IncompleteRotarySweep"),
            (Error::UnrecordedRotaryCompiler, "UnrecordedRotaryCompiler"),
            (Error::UnrecordedRotaryTable, "UnrecordedRotaryTable"),
            (Error::InvalidRotaryReceipt, "InvalidRotaryReceipt"),
            (Error::UnrecordedRotaryFixture, "UnrecordedRotaryFixture"),
            (Error::NonfiniteRotarySweep, "NonfiniteRotarySweep"),
        ] {
            assert_eq!(name, error.to_string());
        }
    }
}
