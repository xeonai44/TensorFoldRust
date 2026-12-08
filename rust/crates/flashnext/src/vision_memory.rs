//! Vision shares the text owner's ceiling; source weights are charged
//! once and request outputs are transient.
//!
//! Port of `zig/src/families/flashnext/vision_memory.zig` (35 lines).

/// The vision path's byte plan (upstream vision_memory.zig:3 Plan).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub source: u64,
    pub weights: u64,
    pub scratch: u64,
    pub rows: u64,
    pub temporary: u64,
}

/// The plan's refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionMemoryError {
    BadVisionMemoryPlan,
    Overflow,
}

impl std::fmt::Display for VisionMemoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            VisionMemoryError::BadVisionMemoryPlan => "BadVisionMemoryPlan",
            VisionMemoryError::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for VisionMemoryError {}

impl Plan {
    /// The extra bytes beyond the text plan: the weights (never below the
    /// source), the scratch, the rows and the temporaries
    /// (upstream vision_memory.zig:11 extra).
    pub fn extra(&self) -> Result<u64, VisionMemoryError> {
        if self.weights < self.source {
            return Err(VisionMemoryError::BadVisionMemoryPlan);
        }
        self.weights
            .checked_add(self.scratch)
            .and_then(|v| v.checked_add(self.rows))
            .and_then(|v| v.checked_add(self.temporary))
            .ok_or(VisionMemoryError::Overflow)
    }

    /// The tower alone: the weights and the scratch (upstream
    /// vision_memory.zig:16 tower).
    pub fn tower(&self) -> Result<u64, VisionMemoryError> {
        self.weights
            .checked_add(self.scratch)
            .ok_or(VisionMemoryError::Overflow)
    }
}

/// What a plan adds to (upstream's `settings.startup_extra`).
pub trait StartupExtra {
    fn startup_extra(&self) -> u64;
    fn set_startup_extra(&mut self, bytes: u64);
}

/// Fold the plan's extra bytes into the settings (upstream
/// vision_memory.zig:20 withPlan).
pub fn with_plan<S: StartupExtra>(settings: &mut S, plan: Plan) -> Result<(), VisionMemoryError> {
    let extra = plan.extra()?;
    let total = settings
        .startup_extra()
        .checked_add(extra)
        .ok_or(VisionMemoryError::Overflow)?;
    settings.set_startup_extra(total);
    Ok(())
}

/// The growth check a load runs (upstream's `run.checkGrowth`).
pub trait Growth {
    type Error;
    fn check_growth(&mut self, bytes: usize) -> Result<(), Self::Error>;
}

/// The load's ceiling check, then the tower constructed (upstream
/// vision_memory.zig:26 loadTower).
pub fn load_tower<T, R: Growth, C>(
    run: &mut R,
    bytes: u64,
    context: C,
    construct: impl FnOnce(C) -> T,
) -> Result<T, R::Error> {
    run.check_growth(usize::try_from(bytes).map_err(|_| {
        // the cast's failure is the caller's Overflow; the trait error
        // carries it as the growth check's own
        unreachable!("the caller's byte count is usized")
    })?)?;
    Ok(construct(context))
}

/// A buffer with a deinit.
pub trait Deinit {
    fn deinit(self);
}

/// The options-allocating run (upstream's `run.allocateOptions`).
pub trait OptionsRun {
    type Buffer: Deinit;
    type Error;
    fn allocate_options(&mut self, n: usize, options: usize) -> Result<Self::Buffer, Self::Error>;
}

/// The output rows and the temporary beside them; a failed temporary
/// de-inits the rows (upstream vision_memory.zig:30 outputs).
pub fn outputs<R: OptionsRun>(
    run: &mut R,
    total: usize,
    most: usize,
    row: usize,
    options: usize,
) -> Result<(R::Buffer, R::Buffer), R::Error> {
    let rows = run.allocate_options(
        total
            .checked_mul(4)
            .and_then(|v| v.checked_mul(row))
            .ok_or_else(|| unreachable!("the caller's sizes"))?,
        options,
    )?;
    let temporary = match run.allocate_options(
        most.checked_mul(row).ok_or_else(|| unreachable!("the caller's sizes"))?,
        options,
    ) {
        Ok(temporary) => temporary,
        Err(e) => {
            rows.deinit();
            return Err(e);
        }
    };
    Ok((rows, temporary))
}
