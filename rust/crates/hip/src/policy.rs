//! What a run may use, resolved once at open; nothing below the engine reads
//! the environment, it reads this.
//!
//! Port of `zig/src/hip/policy.zig` (301 lines).

use crate::caps::{Caps, Generation};
use crate::launches::{affine, Choices};

pub const CHOICES: &str = "matrix,attention,kernels,graphs,stream,gemm,fuse,prefill_step,fill_rows,graph_fail,rccl_lib";

/// Upstream: `policy.zig:9  pub const Choice`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Choice {
    #[default]
    Auto,
    On,
    Off,
}

/// The prefill attention tile: `f32` keeps the one-row kernel.
///
/// Upstream: `policy.zig:11  pub const Attention`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Attention {
    #[default]
    Auto,
    F32,
}

/// One kernel family switched to its reference, apart from
/// `kernels=reference` that switches them all.
///
/// Upstream: `policy.zig:13  pub const Pick`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pick {
    #[default]
    Auto,
    Reference,
}

/// MTP drafting: `--mtp-drafts` and `--mtp-confidence`.
///
/// Upstream: `policy.zig:16  pub const Mtp`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mtp {
    pub drafts: u8,
    pub confidence: f64,
}

impl Default for Mtp {
    fn default() -> Mtp {
        Mtp {
            drafts: 3,
            confidence: 0.3,
        }
    }
}

/// A path a rank reads locally (it never travels with the policy).
///
/// Upstream: `policy.zig:19  pub const Path`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Path {
    buf: String,
}

impl Path {
    pub const MAX: usize = 160;

    /// Upstream: `policy.zig:22  pub fn slice`.
    pub fn slice(&self) -> Option<&str> {
        if self.buf.is_empty() {
            None
        } else {
            Some(&self.buf)
        }
    }

    fn set(&mut self, text: &str) -> Result<(), Error> {
        if text.len() >= Self::MAX {
            return Err(Error::BadValue);
        }
        self.buf.clear();
        self.buf.push_str(text);
        Ok(())
    }
}

/// Why a policy text cannot be applied.
///
/// Upstream: `policy.zig:54  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnknownKey,
    BadValue,
    StepNotAligned,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnknownKey => "unknown policy key",
            Error::BadValue => "bad policy value",
            Error::StepNotAligned => "the step is not aligned",
        })
    }
}

impl std::error::Error for Error {}

/// Upstream: `policy.zig:34  pub const Policy`.
#[derive(Clone, Debug, PartialEq)]
pub struct Policy {
    pub matrix: Choice,
    pub attention: Attention,
    pub kernels: Pick,
    pub graphs: Choice,
    /// Reference kernels one at a time: decode stream tile, prefill GEMM
    /// tile, fused decode tails.
    pub stream: Pick,
    pub gemm: Pick,
    pub fuse: Pick,
    pub prefill_step: u32,
    /// Prompt rows a chunk while other streams decode: a multiple of 64
    /// dividing 1024 (the idle chunk).
    pub fill_rows: u32,
    /// gfx12's matrix prompt tiles (TF_HIP_GFX12_WMMA=1): faster, but they
    /// change a prompt's bytes, so off by default.
    pub gfx12_wmma: bool,
    /// Set from the serve flags, not keys: rank 0's travel to the other ranks.
    pub mtp: Mtp,
    /// Snapshots the radix prompt cache keeps (`--checkpoint-slots`).
    pub slots: u32,
    /// Rank whose graph capture fails on purpose, for the tests of the
    /// fallback (-1: none). Local to a rank.
    pub graph_fail: i32,
    /// The RCCL library to load first. Local to a rank.
    pub rccl_lib: Path,
}

impl Default for Policy {
    fn default() -> Policy {
        Policy {
            matrix: Choice::Auto,
            attention: Attention::Auto,
            kernels: Pick::Auto,
            graphs: Choice::Auto,
            stream: Pick::Auto,
            gemm: Pick::Auto,
            fuse: Pick::Auto,
            prefill_step: 1024,
            fill_rows: 512,
            gfx12_wmma: false,
            mtp: Mtp::default(),
            slots: 8,
            graph_fail: -1,
            rccl_lib: Path::default(),
        }
    }
}

/// Where TF_POLICY and TF_HIP_GFX12_WMMA are read from, once, at
/// resolution.
///
/// Upstream: `policy.zig:181  pub const Env`.
#[derive(Clone, Copy)]
pub struct Env {
    /// Read the process's variables after `vars`.
    pub process: bool,
    pub vars: &'static [(&'static str, &'static str)],
}

impl Env {
    pub const NONE: Env = Env {
        process: false,
        vars: &[],
    };
    pub const CURRENT: Env = Env {
        process: true,
        vars: &[],
    };
}

fn env_get(e: Env, name: &str) -> Option<String> {
    for (key, value) in e.vars {
        if *key == name {
            return Some((*value).to_string());
        }
    }
    if !e.process {
        return None;
    }
    std::env::var(name).ok()
}

/// What resolution found besides the flags (TF_POLICY), for the start-up
/// line.
///
/// Upstream: `policy.zig:190  pub const Notes`.
#[derive(Clone, Debug, Default)]
pub struct Notes {
    buf: String,
}

impl Notes {
    /// Upstream: `policy.zig:194  pub fn add`.
    pub fn add(&mut self, text: &str) {
        if self.buf.len() + text.len() <= 768 {
            self.buf.push_str(text);
        }
    }

    /// Upstream: `policy.zig:201  pub fn text`.
    pub fn text(&self) -> &str {
        &self.buf
    }
}

impl Policy {
    /// The defaults of a GPU serving alone (`ranks` 1): the RDNA 3.5 iGPUs
    /// fill prompts in larger chunks.
    ///
    /// Upstream: `policy.zig:57  pub fn forCaps`.
    pub fn for_caps(caps: Caps, ranks: u32) -> Policy {
        Policy {
            prefill_step: if caps.generation == Generation::Rdna3_5 && ranks == 1 {
                4096
            } else {
                1024
            },
            ..Policy::default()
        }
    }

    /// Whether the decode stream tile is on.
    ///
    /// Upstream: `policy.zig:62  pub fn streamOn`.
    pub fn stream_on(&self) -> bool {
        self.kernels != Pick::Reference && self.stream != Pick::Reference
    }

    /// Whether the prefill GEMM tile (not the reference block tile) takes the
    /// products.
    ///
    /// Upstream: `policy.zig:67  pub fn gemmOn`.
    pub fn gemm_on(&self) -> bool {
        self.kernels != Pick::Reference && self.gemm != Pick::Reference
    }

    /// Whether decode.hip's merged launches are on.
    ///
    /// Upstream: `policy.zig:72  pub fn fused`.
    pub fn fused(&self) -> bool {
        self.kernels != Pick::Reference && self.fuse != Pick::Reference
    }

    /// What the kernel launches choose under this policy.
    ///
    /// Upstream: `policy.zig:77  pub fn choices`.
    pub fn choices(&self) -> Choices {
        let matrix = match self.matrix {
            Choice::Auto => affine::Matrix::Auto,
            Choice::On => affine::Matrix::On,
            Choice::Off => affine::Matrix::Off,
        };
        Choices {
            fuse: self.fused(),
            wide: self.wide_attention(),
            products: affine::Choices {
                matrix,
                stream: self.stream_on(),
                gemm: self.gemm_on(),
                gfx12: self.gfx12_wmma,
            },
        }
    }

    /// Whether the 64-row prefill attention tile is on.
    ///
    /// Upstream: `policy.zig:88  pub fn wideAttention`.
    pub fn wide_attention(&self) -> bool {
        self.attention != Attention::F32
    }

    /// Whether rounds replay captured graphs, on one rank or a group: only
    /// `graphs=off` turns them off.
    ///
    /// Upstream: `policy.zig:93  pub fn graphsOn`.
    pub fn graphs_on(&self) -> bool {
        self.graphs != Choice::Off
    }

    /// Whether rank `rank` declines its captures on purpose (`graph_fail`), to
    /// check that every rank falls back.
    ///
    /// Upstream: `policy.zig:98  pub fn failsCapture`.
    pub fn fails_capture(&self, rank: usize) -> bool {
        self.graph_fail >= 0 && self.graph_fail as usize == rank
    }

    /// Applies `key=value,key=value` (`--policy`'s and TF_POLICY's syntax) over
    /// this policy, all of it or none.
    ///
    /// Upstream: `policy.zig:103  pub fn apply`.
    pub fn apply(&mut self, text: &str) -> Result<(), Error> {
        let mut next = self.clone();
        for pair in text.split([',', ' ']) {
            if pair.is_empty() {
                continue;
            }
            let Some(eq) = pair.find('=') else {
                return Err(Error::BadValue);
            };
            next.set(&pair[..eq], &pair[eq + 1..])?;
        }
        if next.prefill_step == 0 || next.prefill_step % 64 != 0 {
            return Err(Error::StepNotAligned);
        }
        if next.fill_rows == 0
            || next.fill_rows % 64 != 0
            || 1024 % next.fill_rows != 0
        {
            return Err(Error::StepNotAligned);
        }
        *self = next;
        Ok(())
    }

    fn set(&mut self, key: &str, value: &str) -> Result<(), Error> {
        match key {
            "matrix" => self.matrix = parse_choice(value)?,
            "attention" => self.attention = parse_attention(value)?,
            "kernels" => self.kernels = parse_pick(value)?,
            "graphs" => self.graphs = parse_choice(value)?,
            "stream" => self.stream = parse_pick(value)?,
            "gemm" => self.gemm = parse_pick(value)?,
            "fuse" => self.fuse = parse_pick(value)?,
            "prefill_step" => {
                self.prefill_step = value.parse().map_err(|_| Error::BadValue)?;
            }
            "fill_rows" => {
                self.fill_rows = value.parse().map_err(|_| Error::BadValue)?;
            }
            "graph_fail" => {
                self.graph_fail = value.parse().map_err(|_| Error::BadValue)?;
            }
            "rccl_lib" => self.rccl_lib.set(value)?,
            _ => return Err(Error::UnknownKey),
        }
        Ok(())
    }

    /// One line for the start-up log and server info; default and local fields
    /// are left out of the keys.
    ///
    /// Upstream: `policy.zig:126  pub fn format`.
    pub fn format_line(&self) -> String {
        let mut out = format!(
            "matrix={},attention={},kernels={},graphs={},prefill_step={},fill_rows={}",
            choice_name(self.matrix),
            attention_name(self.attention),
            pick_name(self.kernels),
            choice_name(self.graphs),
            self.prefill_step,
            self.fill_rows,
        );
        if self.stream != Pick::Auto {
            out.push_str(&format!(",stream={}", pick_name(self.stream)));
        }
        if self.gemm != Pick::Auto {
            out.push_str(&format!(",gemm={}", pick_name(self.gemm)));
        }
        if self.fuse != Pick::Auto {
            out.push_str(&format!(",fuse={}", pick_name(self.fuse)));
        }
        if self.gfx12_wmma {
            out.push_str(",gfx12_wmma=1");
        }
        if self.graph_fail >= 0 {
            out.push_str(&format!(",graph_fail={}", self.graph_fail));
        }
        if let Some(path) = self.rccl_lib.slice() {
            out.push_str(&format!(",rccl_lib={path}"));
        }
        out.push_str(&format!(
            "; mtp drafts {} under {}, {} snapshots",
            self.mtp.drafts, self.mtp.confidence, self.slots
        ));
        out
    }

    pub const WORD_COUNT: usize = 7;

    /// The policy as a fixed set of words, for rank 0 to send and every rank to
    /// use the same.
    ///
    /// Upstream: `policy.zig:141  pub fn words`.
    pub fn words(&self) -> [u32; Self::WORD_COUNT] {
        let conf = self.mtp.confidence.to_bits();
        let pack = [
            choice_backing(self.matrix),
            attention_backing(self.attention),
            pick_backing(self.kernels),
            choice_backing(self.graphs),
            pick_backing(self.stream),
            pick_backing(self.gemm),
            pick_backing(self.fuse),
            u32::from(self.gfx12_wmma),
        ];
        let mut nibbles: [u32; 2] = [0, 0];
        for (i, v) in pack.iter().enumerate() {
            nibbles[i / 8] |= v << (4 * (i % 8));
        }
        [
            nibbles[0],
            nibbles[1] | (u32::from(self.mtp.drafts) << 24),
            self.prefill_step,
            conf as u32,
            (conf >> 32) as u32,
            self.slots,
            self.fill_rows,
        ]
    }

    /// `local` with every field rank 0 sent; a rank keeps its own graph fault
    /// and library path.
    ///
    /// Upstream: `policy.zig:155  pub fn fromWords`.
    pub fn from_words(w: [u32; Self::WORD_COUNT], local: Policy) -> Policy {
        let mut p = local;
        let mut vals = [0u32; 8];
        for (i, v) in vals.iter_mut().enumerate() {
            *v = (w[i / 8] >> (4 * (i % 8))) & 0xf;
        }
        p.matrix = choice_from_backing(vals[0] as u8);
        p.attention = attention_from_backing(vals[1] as u8);
        p.kernels = pick_from_backing(vals[2] as u8);
        p.graphs = choice_from_backing(vals[3] as u8);
        p.stream = pick_from_backing(vals[4] as u8);
        p.gemm = pick_from_backing(vals[5] as u8);
        p.fuse = pick_from_backing(vals[6] as u8);
        p.gfx12_wmma = vals[7] != 0;
        p.mtp = Mtp {
            drafts: (w[1] >> 24) as u8,
            confidence: f64::from_bits(u64::from(w[3]) | (u64::from(w[4]) << 32)),
        };
        p.prefill_step = w[2];
        p.slots = w[5];
        p.fill_rows = w[6];
        p
    }

    /// The policy: defaults, `flags` (`--policy`), TF_POLICY, then
    /// TF_HIP_GFX12_WMMA; `notes` says when they acted.
    ///
    /// Upstream: `policy.zig:205  pub fn resolve`.
    pub fn resolve(
        flags: &str,
        env: Env,
        notes: &mut Notes,
    ) -> Result<Policy, Error> {
        Policy::resolve_from(Policy::default(), flags, env, notes)
    }

    /// `resolve` over `base` (a GPU's defaults) in place of the plain defaults.
    ///
    /// Upstream: `policy.zig:210  pub fn resolveFrom`.
    pub fn resolve_from(
        mut base: Policy,
        flags: &str,
        env: Env,
        notes: &mut Notes,
    ) -> Result<Policy, Error> {
        base.apply(flags)?;
        if let Some(text) = env_get(env, "TF_POLICY") {
            notes.add(&format!("TF_POLICY={text}; "));
            base.apply(&text)?;
        }
        if let Some(text) = env_get(env, "TF_HIP_GFX12_WMMA") {
            if !text.is_empty() {
                notes.add(&format!("TF_HIP_GFX12_WMMA={text}; "));
                base.gfx12_wmma = if text == "1" {
                    true
                } else if text == "0" {
                    false
                } else {
                    return Err(Error::BadValue);
                };
            }
        }
        Ok(base)
    }
}

/// Whether the smaller chunk admits more of `want` streams than the larger's
/// in `room`, after the `slots` bytes.
///
/// Upstream: `policy.zig:225  pub fn narrows`.
pub fn narrows(room: u64, slots: u64, larger: u64, smaller: u64, per: u64, want: u64) -> bool {
    want.min(room.saturating_sub(slots).saturating_sub(smaller) / per)
        > want.min(room.saturating_sub(slots).saturating_sub(larger) / per)
}

fn choice_name(c: Choice) -> &'static str {
    match c {
        Choice::Auto => "auto",
        Choice::On => "on",
        Choice::Off => "off",
    }
}

fn attention_name(a: Attention) -> &'static str {
    match a {
        Attention::Auto => "auto",
        Attention::F32 => "f32",
    }
}

fn pick_name(p: Pick) -> &'static str {
    match p {
        Pick::Auto => "auto",
        Pick::Reference => "reference",
    }
}

fn parse_choice(text: &str) -> Result<Choice, Error> {
    match text {
        "auto" => Ok(Choice::Auto),
        "on" => Ok(Choice::On),
        "off" => Ok(Choice::Off),
        _ => Err(Error::BadValue),
    }
}

fn parse_attention(text: &str) -> Result<Attention, Error> {
    match text {
        "auto" => Ok(Attention::Auto),
        "f32" => Ok(Attention::F32),
        _ => Err(Error::BadValue),
    }
}

fn parse_pick(text: &str) -> Result<Pick, Error> {
    match text {
        "auto" => Ok(Pick::Auto),
        "reference" => Ok(Pick::Reference),
        _ => Err(Error::BadValue),
    }
}

fn choice_backing(c: Choice) -> u32 {
    match c {
        Choice::Auto => 0,
        Choice::On => 1,
        Choice::Off => 2,
    }
}

fn attention_backing(a: Attention) -> u32 {
    match a {
        Attention::Auto => 0,
        Attention::F32 => 1,
    }
}

fn pick_backing(p: Pick) -> u32 {
    match p {
        Pick::Auto => 0,
        Pick::Reference => 1,
    }
}

fn choice_from_backing(v: u8) -> Choice {
    match v {
        0 => Choice::Auto,
        1 => Choice::On,
        _ => Choice::Off,
    }
}

fn attention_from_backing(v: u8) -> Attention {
    match v {
        0 => Attention::Auto,
        _ => Attention::F32,
    }
}

fn pick_from_backing(v: u8) -> Pick {
    match v {
        0 => Pick::Auto,
        _ => Pick::Reference,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors policy.zig:236: apply sets fields and refuses what it does not
    /// know.
    #[test]
    fn apply_sets_fields_and_refuses_what_it_does_not_know() {
        let mut p = Policy::default();
        p.apply("matrix=off, kernels=reference,prefill_step=2048")
            .expect("apply");
        assert_eq!(p.matrix, Choice::Off);
        assert_eq!(p.kernels, Pick::Reference);
        assert_eq!(p.prefill_step, 2048);
        assert_eq!(p.apply("wmma=on"), Err(Error::UnknownKey));
        assert_eq!(p.apply("mtp_drafts=2"), Err(Error::UnknownKey));
        assert_eq!(p.apply("matrix=maybe"), Err(Error::BadValue));
        assert_eq!(p.apply("prefill_step=1000"), Err(Error::StepNotAligned));
        p.apply("fill_rows=256").expect("fill_rows");
        assert_eq!(p.fill_rows, 256);
        for bad in ["fill_rows=0", "fill_rows=100", "fill_rows=384", "fill_rows=2048"] {
            assert_eq!(p.apply(bad), Err(Error::StepNotAligned), "{bad}");
        }
        assert_eq!(p.fill_rows, 256);
    }

    /// Mirrors policy.zig:252: the RDNA 3.5 iGPUs default to larger prompt
    /// chunks and every flag still overrides.
    #[test]
    fn the_rdna_3_5_igpus_default_to_larger_prompt_chunks_and_every_flag_still_overrides() {
        let mut notes = Notes::default();
        let igpu = Policy::for_caps(Caps::of("gfx1151").expect("gfx1151"), 1);
        assert_eq!(igpu.prefill_step, 4096);
        assert_eq!(Policy::for_caps(Caps::of("gfx1100").expect("gfx1100"), 1).prefill_step, 1024);
        // a group keeps 1024: the larger chunk's scratch has no fallback agreed across ranks
        assert_eq!(Policy::for_caps(Caps::of("gfx1151").expect("gfx1151"), 2).prefill_step, 1024);
        assert_eq!(
            Policy::resolve_from(igpu.clone(), "", Env::NONE, &mut notes)
                .expect("resolve")
                .prefill_step,
            4096
        );
        assert_eq!(
            Policy::resolve_from(igpu.clone(), "prefill_step=1024", Env::NONE, &mut notes)
                .expect("resolve")
                .prefill_step,
            1024
        );
        let env = Env {
            process: false,
            vars: &[("TF_POLICY", "prefill_step=2048")],
        };
        assert_eq!(
            Policy::resolve_from(igpu, "", env, &mut notes)
                .expect("resolve")
                .prefill_step,
            2048
        );
    }

    /// Mirrors policy.zig:269: a policy survives its words.
    #[test]
    fn a_policy_survives_its_words() {
        let mut p = Policy {
            mtp: Mtp {
                drafts: 2,
                confidence: 0.25,
            },
            slots: 4,
            graph_fail: 1,
            gfx12_wmma: true,
            ..Policy::default()
        };
        p.apply("matrix=on,attention=f32,graphs=off,fuse=reference,fill_rows=128")
            .expect("apply");
        let back = Policy::from_words(p.words(), Policy { graph_fail: 1, ..Policy::default() });
        assert_eq!(p, back);
    }

    /// Mirrors policy.zig:280: TF_POLICY speaks after the flags, and the
    /// reference switches.
    #[test]
    fn tf_policy_speaks_after_the_flags_and_the_reference_switches() {
        let mut notes = Notes::default();
        let env = Env {
            process: false,
            vars: &[(
                "TF_POLICY",
                "matrix=on,stream=reference,attention=f32,graphs=off",
            )],
        };
        let p = Policy::resolve("matrix=off", env, &mut notes).expect("resolve");
        assert_eq!(p.matrix, Choice::On);
        assert!(
            !p.stream_on() && p.gemm_on() && p.fused() && !p.wide_attention()
        );
        assert!(!p.graphs_on());
        assert!(notes.text().contains("TF_POLICY="));
        let mut reference = Policy::default();
        reference.apply("kernels=reference").expect("apply");
        assert!(!reference.stream_on() && !reference.gemm_on() && !reference.fused());
    }

    /// Mirrors policy.zig:292: graphs are on at any world size unless the
    /// policy turns them off.
    #[test]
    fn graphs_are_on_at_any_world_size_unless_the_policy_turns_them_off() {
        let mut p = Policy::default();
        assert!(p.graphs_on());
        p.apply("graphs=on").expect("apply");
        assert!(p.graphs_on());
        p.apply("graphs=off").expect("apply");
        assert!(!p.graphs_on());
    }

    /// Mirrors policy.zig:304: TF_HIP_GFX12_WMMA turns gfx12's matrix prompt
    /// tiles on, only as 1, and they stay off by default.
    #[test]
    fn tf_hip_gfx12_wmma_turns_gfx12s_matrix_prompt_tiles_on_only_as_1_and_they_stay_off_by_default() {
        let mut notes = Notes::default();
        assert!(
            !Policy::resolve("", Env::NONE, &mut notes)
                .expect("resolve")
                .gfx12_wmma
        );
        let env = Env {
            process: false,
            vars: &[("TF_HIP_GFX12_WMMA", "")],
        };
        assert!(
            !Policy::resolve("", env, &mut notes)
                .expect("resolve")
                .gfx12_wmma
        );
        let env = Env {
            process: false,
            vars: &[("TF_HIP_GFX12_WMMA", "0")],
        };
        assert!(
            !Policy::resolve("", env, &mut notes)
                .expect("resolve")
                .gfx12_wmma
        );
        let env = Env {
            process: false,
            vars: &[("TF_HIP_GFX12_WMMA", "1")],
        };
        let on = Policy::resolve("", env, &mut notes).expect("resolve");
        assert!(on.gfx12_wmma && on.choices().products.gfx12);
        assert!(!Policy::default().choices().products.gfx12);
        let env = Env {
            process: false,
            vars: &[("TF_HIP_GFX12_WMMA", "on")],
        };
        assert_eq!(
            Policy::resolve("", env, &mut notes),
            Err(Error::BadValue)
        );
    }

    /// Port-added: the formatted start-up line and `narrows` keep upstream's
    /// fields and saturating subtraction.
    #[test]
    fn port_added_format_line_and_narrows_follow_the_fields() {
        let mut p = Policy::default();
        p.apply("matrix=off,fuse=reference,graph_fail=1,rccl_lib=/opt/librccl.so")
            .expect("apply");
        let line = p.format_line();
        assert!(line.starts_with(
            "matrix=off,attention=auto,kernels=auto,graphs=auto,prefill_step=1024,fill_rows=512"
        ));
        assert!(line.contains(",fuse=reference"));
        assert!(line.contains(",graph_fail=1"));
        assert!(line.contains(",rccl_lib=/opt/librccl.so"));
        assert!(line.ends_with("; mtp drafts 3 under 0.3, 8 snapshots"));
        assert!(p.fails_capture(1));
        assert!(!p.fails_capture(0));
        assert!(narrows(100, 0, 64, 32, 1, 100));
        assert!(!narrows(10, 20, 64, 32, 1, 100));
        assert_eq!(crate::launches::matrix_name(affine::Matrix::Auto), "auto");
    }
}
