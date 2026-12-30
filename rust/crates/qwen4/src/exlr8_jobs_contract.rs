//! Integer selector contracts: exact templates, members and side-scale offsets
//! at the serving window boundaries.
//!
//! Port of `zig/src/families/qwen4/exlr8_jobs_contract.zig` (97 lines) and
//! the host-shared selector walk of `exlr8_contract_test.zig` (the device
//! runners' source checks are not host logic). Upstream carries no inline
//! test in the contract file; the port-added host walk mirrors the contract
//! test's good gates (nonfinite, repeat, shapes pass; sums N/A) and the
//! wrong-selector control (shapes fails).
//!
//! Labelled adaptations:
//! - Upstream's `B: anytype` device backend is the [`Exlr8JobsBackend`] trait
//!   with the same bind/launch/rig surface.
//! - `Fixture::init` returns `Result` over `exlr8_pack::jobs`'s error (upstream
//!   only fails on allocation).
//! - The expected raw bytes are the `#[repr(C)]` [`Job`] records serialized in
//!   native-endian field order (matching `std.mem.sliceAsBytes`) via an
//!   explicit safe word writer; no `unsafe` byte cast.
//! - `Control` keeps upstream's names `production` / `wrong_selector` through
//!   [`Control::tag`].

use tensorfold_core::contract::gates::{Fail, Hooks, Kernel};
use tensorfold_core::contract::{Accum, Elem, Gate as ContractGate, Nan, Shape, Spec, Tile};
use tensorfold_core::contract::rows::Fill;
use tensorfold_core::exlr8_job::Job;

use crate::exlr8_pack::{self, Descriptor, TOP};

/// The 16-row selector chunks (upstream `exlr8_jobs_contract.zig:18`).
pub const CHUNK_ROWS: usize = 16;
/// The descriptors each fixture supplies (`:16`).
pub const DESCRIPTORS: usize = 256;

/// Upstream: `exlr8_jobs_contract.zig:5  pub const Control`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Production,
    WrongSelector,
}

impl Control {
    #[must_use]
    pub fn tag(self) -> &'static str {
        match self {
            Control::Production => "production",
            Control::WrongSelector => "wrong_selector",
        }
    }
}

/// Upstream: `exlr8_jobs_contract.zig:7  pub const served`.
pub const SERVED: [Shape; 3] = [
    Shape { rows: 1, n: 256, k: 8 },
    Shape { rows: 4, n: 256, k: 8 },
    Shape { rows: 128, n: 256, k: 8 },
];

/// One job's raw bytes in the record's field order (native endian).
pub fn job_bytes(job: &Job) -> Vec<u8> {
    let mut out = Vec::with_capacity(std::mem::size_of::<Job>());
    for word in [
        job.k,
        job.blocks,
        job.base,
        job.in_scale,
        job.out_scale,
        job.out_sign,
        job.out_block,
        job.x_col,
        job.y_col,
        job.raw,
        job.members,
        job.count,
    ] {
        out.extend_from_slice(&word.to_ne_bytes());
    }
    out
}

fn jobs_bytes(jobs: &[Job]) -> Vec<u8> {
    let mut out = Vec::with_capacity(std::mem::size_of_val(jobs));
    for job in jobs {
        out.extend_from_slice(&job_bytes(job));
    }
    out
}

fn words_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_ne_bytes());
    }
    out
}

/// Upstream: `exlr8_jobs_contract.zig:8  pub const Fixture`.
pub struct Fixture {
    pub rows: usize,
    pub descriptors: Vec<Descriptor>,
    pub picks: Vec<i32>,
    pub expected: Vec<u8>,
    pub lengths: [usize; 5],
}

impl Fixture {
    /// Upstream: `exlr8_jobs_contract.zig:15  pub fn init`.
    ///
    /// # Errors
    /// [`exlr8_pack::Error`] from the selector job builder.
    pub fn init(rows: usize, seed: u64) -> Result<Fixture, exlr8_pack::Error> {
        let slots = rows * TOP;
        let mut descriptors = vec![Descriptor::default(); DESCRIPTORS];
        for (e, d) in descriptors.iter_mut().enumerate() {
            d.suh = (e * 512 + 17) as u32;
            d.sv = (e * 16 + 23) as u32;
            for (i, j) in d.gu.iter_mut().enumerate() {
                *j = Job {
                    k: (0x8000_0000usize + e * 16 + i) as u32,
                    blocks: 16,
                    base: (e * 192 + i * 16) as u32,
                    in_scale: (e * 144 + i) as u32,
                    out_scale: (0xffff_0000usize + i) as u32,
                    out_sign: 0xffff_ffff,
                    out_block: e as u32,
                    x_col: 0,
                    y_col: ((i % 4) * 128) as u32,
                    raw: 0,
                    members: 0,
                    count: 0,
                };
            }
            for (i, j) in d.down.iter_mut().enumerate() {
                *j = Job {
                    k: (e * 17 + 6) as u32,
                    blocks: 4,
                    base: (e * 192 + 128 + i * 4) as u32,
                    raw: 1,
                    y_col: (i * 128) as u32,
                    ..Job::default()
                };
            }
        }
        let mut picks = vec![0i32; slots + 1];
        for (i, id) in picks.iter_mut().enumerate() {
            *id = ((i * 31 + (seed % 256) as usize) % 256) as i32;
        }
        let job_size = std::mem::size_of::<Job>();
        let lengths: [usize; 5] = [
            slots * 8 * job_size,
            slots * 16 * job_size,
            slots * 2 * 4,
            slots * 4,
            slots * 4,
        ];
        let mut gu = vec![Job::default(); slots * 8];
        let mut down = vec![Job::default(); slots * 16];
        let mut members = vec![0u32; slots * 2];
        let mut suh = vec![0u32; slots];
        let mut sv = vec![0u32; slots];
        let mut start = 0usize;
        while start < rows {
            let n = CHUNK_ROWS.min(rows - start);
            let at = start * 8;
            let count = n * 8;
            exlr8_pack::jobs(
                &descriptors,
                &picks[at..at + count],
                n,
                &mut gu[at * 8..at * 8 + count * 8],
                &mut down[at * 16..at * 16 + count * 16],
                &mut members[at * 2..at * 2 + count * 2],
                &mut suh[at..at + count],
                &mut sv[at..at + count],
            )?;
            start += CHUNK_ROWS.min(rows - start);
            let _ = count;
        }
        let mut expected = Vec::with_capacity(lengths.iter().sum());
        expected.extend_from_slice(&jobs_bytes(&gu));
        expected.extend_from_slice(&jobs_bytes(&down));
        expected.extend_from_slice(&words_bytes(&members));
        expected.extend_from_slice(&words_bytes(&suh));
        expected.extend_from_slice(&words_bytes(&sv));
        Ok(Fixture {
            rows,
            descriptors,
            picks,
            expected,
            lengths,
        })
    }
}

/// The device backend the contract drives (upstream `B`).
pub trait Exlr8JobsBackend {
    type Rig;

    const NAME: &'static str;

    /// Reset the rig before a fresh fixture (upstream `rig.reset()`).
    fn reset(&mut self, rig: &mut Self::Rig);

    /// Bind the fixture's descriptor/pick inputs and output ranges.
    fn bind(&mut self, rig: &mut Self::Rig, fixture: &Fixture, control: Control) -> Result<(), Fail>;

    /// One launch over the bound fixture.
    fn launch(&mut self, rig: &mut Self::Rig, fixture: &Fixture, control: Control) -> Result<(), Fail>;

    /// Every input's bytes now.
    fn inputs<'r>(&mut self, rig: &'r mut Self::Rig) -> Result<&'r [u8], Fail>;

    /// The guarded outputs' bytes (without the guard margins).
    fn output<'r>(&mut self, rig: &'r mut Self::Rig) -> Result<&'r [u8], Fail>;

    /// The guard bytes around every output still hold.
    fn intact(&mut self, rig: &mut Self::Rig) -> Result<bool, Fail>;

    /// Whether any output overlaps an input (always false here).
    fn overlap(&mut self, _rig: &mut Self::Rig) -> bool {
        false
    }

    fn deinit(&mut self) {}
}

/// Upstream: `exlr8_jobs_contract.zig:49  pub fn Case`.
pub struct Case<B: Exlr8JobsBackend> {
    pub rig: B::Rig,
    pub backend: B,
    pub control: Control,
    pub fixture: Option<Fixture>,
}

impl<B: Exlr8JobsBackend> Case<B> {
    /// A production case (upstream defaults).
    pub fn new(backend: B, rig: B::Rig) -> Case<B> {
        Case {
            rig,
            backend,
            control: Control::Production,
            fixture: None,
        }
    }

    /// Upstream's `fixture.expected` reference converted to f64 with zero mag,
    /// the kernel's raw-byte reference.
    fn reference_bytes(f: &Fixture, want: &mut [f64], mag: &mut [f64]) -> Result<(), Fail> {
        if want.len() != f.expected.len() || mag.len() != f.expected.len() {
            return Err("reference length differs from the fixture".to_string().into());
        }
        for (byte, v) in f.expected.iter().zip(want.iter_mut()) {
            *v = f64::from(*byte);
        }
        mag.fill(0.0);
        Ok(())
    }

    /// Upstream: `exlr8_jobs_contract.zig:63  pub fn kernel`.
    ///
    /// # Errors
    /// None; the returned kernel carries the spec and hooks.
    #[must_use]
    pub fn kernel(self) -> Kernel<'static>
    where
        B: 'static,
    {
        let label = format!("{} Qwen4 EXLR8 jobs {}", B::NAME, self.control.tag());
        let control = match self.control {
            Control::Production => None,
            Control::WrongSelector => Some(ContractGate::Shapes),
        };
        let mut spec = Spec::new(
            label,
            Accum::None,
            depth,
            Elem::Raw,
            &SERVED,
        );
        spec.nan = Nan::Stated(
            "Integer template copies have no floating classes or sums; every output byte is exact",
        );
        spec.tiles = [Tile::default(); 3];
        Kernel {
            spec,
            hooks: Box::new(self),
            control,
            input_group: None,
            init_error: None,
        }
    }
}

/// Upstream `exlr8_jobs_contract.zig:59  fn depth`: zero, no sums.
fn depth(_: Shape) -> usize {
    0
}

impl<B: Exlr8JobsBackend> Hooks for Case<B> {
    fn prepare(&mut self, shape: Shape, _fill: Fill, seed: u64) -> Result<bool, Fail> {
        if shape.rows == 0 || shape.rows > 128 || shape.n != 256 || shape.k != 8 {
            return Ok(false);
        }
        self.backend.reset(&mut self.rig);
        let fixture = Fixture::init(shape.rows, seed).map_err(|e| -> Fail { Box::new(e) })?;
        self.backend.bind(&mut self.rig, &fixture, self.control)?;
        self.fixture = Some(fixture);
        Ok(true)
    }

    fn run(&mut self) -> Result<(), Fail> {
        let fixture = self.fixture.as_ref().expect("prepared");
        let before = self.backend.inputs(&mut self.rig)?.to_vec();
        for _ in 0..5 {
            self.backend.launch(&mut self.rig, fixture, self.control)?;
            if !self.backend.intact(&mut self.rig)? {
                return Err("Qwen4Exlr8SelectorGuard".to_string().into());
            }
            let now = self.backend.inputs(&mut self.rig)?;
            if before != now {
                return Err("Qwen4Exlr8SelectorChangedInput".to_string().into());
            }
            if self.control == Control::Production
                && fixture.expected != self.backend.output(&mut self.rig)?
            {
                return Err("Qwen4Exlr8SelectorMismatch".to_string().into());
            }
        }
        Ok(())
    }

    fn count(&mut self) -> usize {
        self.fixture.as_ref().map_or(0, |f| f.expected.len())
    }

    fn output(&mut self) -> Result<&[u8], Fail> {
        self.backend.output(&mut self.rig)
    }

    fn inputs(&mut self) -> Result<&[u8], Fail> {
        self.backend.inputs(&mut self.rig)
    }

    fn intact(&mut self) -> Result<bool, Fail> {
        self.backend.intact(&mut self.rig)
    }

    fn overlap(&mut self) -> bool {
        self.backend.overlap(&mut self.rig)
    }

    fn reference(&mut self, want: &mut [f64], mag: &mut [f64]) -> Result<(), Fail> {
        let fixture = self.fixture.as_ref().expect("prepared");
        Self::reference_bytes(fixture, want, mag)
    }

    fn check(&mut self, _at: ContractGate) -> Result<Option<String>, Fail> {
        if !self.backend.intact(&mut self.rig)? {
            return Ok(Some("selector wrote outside a guarded payload".to_string()));
        }
        let expected = self.fixture.as_ref().expect("prepared").expected.clone();
        if expected != self.backend.output(&mut self.rig)? {
            return Ok(Some(
                "selected templates, row members or scale offsets differ".to_string(),
            ));
        }
        Ok(None)
    }

    fn has_check(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exlr8_pack::{HIDDEN, UNITS, WINDOW};
    use tensorfold_core::contract::gates::{self, Verdict};

    /// A host backend that runs the ported selector (`exlr8_pack::jobs`) over
    /// owned buffers: the Rust stand-in for `exlr8_contract_test.zig`'s
    /// `qwen4_exlr8_jobs_host` shared selector.
    struct HostRig {
        inputs: Vec<u8>,
        outputs: Vec<u8>,
    }

    struct HostBackend;

    impl Exlr8JobsBackend for HostBackend {
        type Rig = HostRig;

        const NAME: &'static str = "host shared selector";

        fn reset(&mut self, rig: &mut HostRig) {
            rig.inputs.clear();
            rig.outputs.clear();
        }

        fn bind(&mut self, rig: &mut HostRig, fixture: &Fixture, _control: Control) -> Result<(), Fail> {
            let mut inputs = fixture.descriptors.iter().flat_map(Descriptor::as_bytes).collect::<Vec<_>>();
            for id in &fixture.picks {
                inputs.extend_from_slice(&id.to_ne_bytes());
            }
            rig.inputs = inputs;
            rig.outputs = vec![0u8; fixture.lengths.iter().sum()];
            Ok(())
        }

        fn launch(&mut self, rig: &mut HostRig, fixture: &Fixture, control: Control) -> Result<(), Fail> {
            let slots = fixture.rows * TOP;
            let mut gu = vec![Job::default(); slots * 8];
            let mut down = vec![Job::default(); slots * 16];
            let mut members = vec![0u32; slots * 2];
            let mut suh = vec![0u32; slots];
            let mut sv = vec![0u32; slots];
            let shift = usize::from(control == Control::WrongSelector);
            let mut start = 0usize;
            while start < fixture.rows {
                let n = CHUNK_ROWS.min(fixture.rows - start);
                let at = start * 8;
                let count = n * 8;
                exlr8_pack::jobs(
                    &fixture.descriptors,
                    &fixture.picks[at + shift..at + shift + count],
                    n,
                    &mut gu[at * 8..at * 8 + count * 8],
                    &mut down[at * 16..at * 16 + count * 16],
                    &mut members[at * 2..at * 2 + count * 2],
                    &mut suh[at..at + count],
                    &mut sv[at..at + count],
                )
                .map_err(|e| -> Fail { Box::new(e) })?;
                start += CHUNK_ROWS.min(fixture.rows - start);
            }
            let mut out = Vec::new();
            out.extend_from_slice(&jobs_bytes(&gu));
            out.extend_from_slice(&jobs_bytes(&down));
            out.extend_from_slice(&words_bytes(&members));
            out.extend_from_slice(&words_bytes(&suh));
            out.extend_from_slice(&words_bytes(&sv));
            rig.outputs = out;
            Ok(())
        }

        fn inputs<'r>(&mut self, rig: &'r mut HostRig) -> Result<&'r [u8], Fail> {
            Ok(&rig.inputs)
        }

        fn output<'r>(&mut self, rig: &'r mut HostRig) -> Result<&'r [u8], Fail> {
            Ok(&rig.outputs)
        }

        fn intact(&mut self, _rig: &mut HostRig) -> Result<bool, Fail> {
            Ok(true)
        }
    }

    fn host_case(control: Control) -> Case<HostBackend> {
        let mut case = Case::new(HostBackend, HostRig { inputs: Vec::new(), outputs: Vec::new() });
        case.control = control;
        case
    }

    /// Mirrors `exlr8_contract_test.zig:59` ("Qwen4 EXLR8 experts: real
    /// selector contract gates and wrong-selector control reach both device
    /// collectors"): good gates nonfinite/repeat/shapes pass, sums is N/A, and
    /// the wrong-selector control fails shapes. The device runner source
    /// ordering assertions are not host logic.
    #[test]
    fn the_selector_contract_gates_and_wrong_selector_control() {
        let old = gates::QUIET.swap(true, std::sync::atomic::Ordering::Relaxed);
        for gate in [ContractGate::Nonfinite, ContractGate::Repeat, ContractGate::Shapes] {
            let c = host_case(Control::Production);
            let k = c.kernel();
            assert!(candidate_is_pass(k, gate).is_some());
        }
        {
            let c = host_case(Control::Production);
            let k = c.kernel();
            assert!(candidate_is_pass(k, ContractGate::Sums).is_none());
        }
        let bad = host_case(Control::WrongSelector);
        let mut k = bad.kernel();
        // a failing control is accepted by the harness at its declared gate
        let verdict = gates::one(ContractGate::Shapes, &mut k, 0x367);
        gates::QUIET.store(old, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(verdict.unwrap(), Verdict::Fail);
    }

    /// Runs one gate and returns some marker when the verdict is Pass, None
    /// otherwise (helper keeps the quiet flag restored by the caller).
    fn candidate_is_pass(mut k: Kernel<'static>, gate: ContractGate) -> Option<()> {
        let verdict = gates::one(gate, &mut k, 0x367).unwrap();
        (verdict == Verdict::Pass).then_some(())
    }

    /// Port-added: the fixture's chunked job builder equals the single-pass
    /// `exlr8_pack::jobs` for all served rows; expected bytes and lengths match
    /// the five outputs.
    #[test]
    fn the_fixture_equals_the_single_pass_selector_at_every_served_width() {
        for rows in [1usize, 4, 16] {
            let f = Fixture::init(rows, 0x367).unwrap();
            let slots = rows * TOP;
            assert_eq!(f.descriptors.len(), DESCRIPTORS);
            assert_eq!(f.picks.len(), slots + 1);
            let mut gu = vec![Job::default(); slots * 8];
            let mut down = vec![Job::default(); slots * 16];
            let mut members = vec![0u32; slots * 2];
            let mut suh = vec![0u32; slots];
            let mut sv = vec![0u32; slots];
            exlr8_pack::jobs(
                &f.descriptors,
                &f.picks[..slots],
                rows,
                &mut gu,
                &mut down,
                &mut members,
                &mut suh,
                &mut sv,
            )
            .unwrap();
            let mut want = Vec::new();
            want.extend_from_slice(&jobs_bytes(&gu));
            want.extend_from_slice(&jobs_bytes(&down));
            want.extend_from_slice(&words_bytes(&members));
            want.extend_from_slice(&words_bytes(&suh));
            want.extend_from_slice(&words_bytes(&sv));
            assert_eq!(f.expected, want);
            assert_eq!(want.len(), f.lengths.iter().sum::<usize>());
            // the extra pick element is present for the shifted wrong control
            assert_eq!(f.picks[slots], ((slots * 31 + 0x67) % 256) as i32);
        }
        // rows past one selector window (17, 128) still build by chunks
        for rows in [17usize, 128] {
            let f = Fixture::init(rows, 0x367).unwrap();
            assert_eq!(f.expected.len(), f.lengths.iter().sum::<usize>());
            assert_eq!(f.picks.len(), rows * TOP + 1);
        }
        assert_eq!(std::mem::size_of::<Descriptor>(), 2 * UNITS * std::mem::size_of::<Job>() + (HIDDEN / 128) * std::mem::size_of::<Job>() + 8);
        assert_eq!(std::mem::size_of::<Job>(), 48);
        assert_eq!(WINDOW, 16);
    }

    /// Mirrors the fake-backend metadata walk of `gdn_contract` style:
    /// prepare's shape gate and the spec's fields.
    #[test]
    fn the_case_admits_only_the_served_shapes_and_builds_its_spec() {
        let mut c = Case::new(HostBackend, HostRig { inputs: Vec::new(), outputs: Vec::new() });
        assert!(c
            .prepare(Shape { rows: 4, n: 256, k: 8 }, Fill::Random, 1)
            .unwrap());
        assert!(!c
            .prepare(Shape { rows: 0, n: 256, k: 8 }, Fill::Random, 1)
            .unwrap());
        assert!(!c
            .prepare(Shape { rows: 129, n: 256, k: 8 }, Fill::Random, 1)
            .unwrap());
        assert!(!c
            .prepare(Shape { rows: 4, n: 128, k: 8 }, Fill::Random, 1)
            .unwrap());
        assert!(!c
            .prepare(Shape { rows: 4, n: 256, k: 4 }, Fill::Random, 1)
            .unwrap());
        let k = host_case(Control::Production).kernel();
        assert_eq!(k.spec.accum, Accum::None);
        assert_eq!(k.spec.out, Elem::Raw);
        assert_eq!(k.spec.served, &SERVED);
        assert_eq!((k.spec.depth)(Shape { rows: 4, n: 256, k: 8 }), 0);
        assert_eq!(k.control, None);
        assert!(k.spec.name.contains("Qwen4 EXLR8 jobs production"));
        assert!(matches!(k.spec.nan, Nan::Stated(_)));
        let k = host_case(Control::WrongSelector).kernel();
        assert_eq!(k.control, Some(ContractGate::Shapes));
        assert!(k.spec.name.contains("Qwen4 EXLR8 jobs wrong_selector"));
    }
}
