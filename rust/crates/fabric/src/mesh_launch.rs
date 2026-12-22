//! One launch description per rank: the server's flags and a family's legacy
//! rank variables resolved once.
//!
//! Port of `zig/src/fabric/mesh/launch.zig` (220 lines).

use crate::mesh::{self, Degrees, Mesh};

/// The families whose rank variables are aliases of the flags; `Other` has
/// none (Flash Next, HIP, ...).
///
/// Upstream: `launch.zig:6  pub const Family`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Glm,
    Minimax,
    Nemotron,
    Other,
}

/// The launch flags as given: None when absent, so an alias can fill the
/// field.
///
/// Upstream: `launch.zig:9  pub const Flags`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Flags<'a> {
    pub tp: Option<u32>,
    pub pp: Option<u32>,
    pub rank: Option<u32>,
    pub master: Option<&'a str>,
    pub port: Option<u16>,
}

/// Where the world and rank came from, for the start-up line.
///
/// Upstream: `launch.zig:18  pub const Source`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Flags,
    Alias,
    Mixed,
    Default,
}

/// One rank's resolved launch (upstream `launch.zig:20 Launch`).
#[derive(Clone, Copy, Debug)]
pub struct Launch<'a> {
    pub tensor: u32,
    pub pipeline: u32,
    pub rank: u32,
    pub master: Option<&'a str>,
    pub port: u16,
    pub from: Source,
    /// The alias names read (None when none), for the server's warning and
    /// retirement check.
    pub world_name: Option<&'static str>,
    pub rank_name: Option<&'static str>,
}

impl Launch<'_> {
    /// The launch's mesh: its tensor group.
    ///
    /// Upstream: `launch.zig:31  pub fn mesh`.
    ///
    /// # Errors
    /// The mesh's degree or rank refusal.
    pub fn mesh(&self) -> Result<Mesh, mesh::Error> {
        Mesh::init(
            Degrees { tensor: self.tensor, pipeline: self.pipeline, ..Degrees::default() },
            self.rank,
        )
    }
}

/// Why a launch was not resolved.
///
/// Upstream: `launch.zig:36  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    PartialAlias,
    BadAlias,
    BadFlag,
    Disagree,
    NoPlace,
    PipelineNotServed,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::PartialAlias => "PartialAlias",
            Error::BadAlias => "BadAlias",
            Error::BadFlag => "BadFlag",
            Error::Disagree => "Disagree",
            Error::NoPlace => "NoPlace",
            Error::PipelineNotServed => "PipelineNotServed",
        })
    }
}

impl std::error::Error for Error {}

/// `--master-port`'s default (core/engine_api.zig).
pub const DEFAULT_PORT: u16 = 29551;
/// The most ranks a launch names (the fabric/tp bootstrap's bound).
pub const MAX_RANKS: u32 = 64;

/// A family's legacy world and rank variables.
///
/// Upstream: `launch.zig:43  pub const Names`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Names {
    pub world: &'static str,
    pub rank: &'static str,
}

/// A family's legacy world and rank variables.
///
/// Upstream: `launch.zig:46  pub fn names`.
pub fn names(f: Family) -> Option<Names> {
    match f {
        Family::Glm => Some(Names { world: "TF_GLM_WORLD", rank: "TF_GLM_RANK" }),
        Family::Minimax => Some(Names { world: "TF_MINIMAX_WORLD", rank: "TF_MINIMAX_RANK" }),
        Family::Nemotron => Some(Names { world: "TF_NEMOTRON_WORLD", rank: "TF_NEMOTRON_RANK" }),
        Family::Other => None,
    }
}

/// Where a launch reads a name: upstream's `lookup.get(name) ?[]const u8`.
pub trait Lookup {
    fn get(&self, name: &str) -> Option<&str>;
}

/// Flags and aliases merged field by field; the bounds the family checks stay
/// its own.
///
/// Upstream: `launch.zig:56  pub fn resolve`.
///
/// # Errors
/// [`Error::PartialAlias`] or [`Error::BadAlias`] for the alias pair,
/// [`Error::BadFlag`] for the flags' ranges, [`Error::PipelineNotServed`] for
/// a pipeline above one, [`Error::Disagree`] when both name a field,
/// [`Error::NoPlace`] for GLM with no place.
pub fn resolve<'a>(
    f: Flags<'a>,
    lookup: &dyn Lookup,
    family: Family,
) -> Result<Launch<'a>, Error> {
    // 1. the alias pair: both names or neither, each a whole number, as the
    // family readers took them
    let mut alias_world: Option<u32> = None;
    let mut alias_rank: Option<u32> = None;
    let mut read: Option<Names> = None;
    if let Some(n) = names(family) {
        let w = lookup.get(n.world);
        let r = lookup.get(n.rank);
        if w.is_some() != r.is_some() {
            return Err(Error::PartialAlias);
        }
        if let Some(w) = w {
            alias_world = Some(w.parse().map_err(|_| Error::BadAlias)?);
            alias_rank = Some(r.expect("the pair").parse().map_err(|_| Error::BadAlias)?);
            read = Some(n);
        }
    }
    // 2. the flags' own ranges
    if let Some(t) = f.tp
        && !(1..=MAX_RANKS).contains(&t)
    {
        return Err(Error::BadFlag);
    }
    if let Some(p) = f.pp {
        if !(1..=MAX_RANKS).contains(&p) {
            return Err(Error::BadFlag);
        }
        if p > 1 {
            return Err(Error::PipelineNotServed);
        }
    }
    if let (Some(tp), Some(rank)) = (f.tp, f.rank)
        && rank >= tp
    {
        return Err(Error::BadFlag);
    }
    // 3. merge: a field given by both must agree
    let world = merged(f.tp, alias_world)?;
    let rank = merged(f.rank, alias_rank)?;
    // 4. defaults: GLM never had one (the family refuses with its own message)
    if world.is_none() && family == Family::Glm {
        return Err(Error::NoPlace);
    }
    let out = Launch {
        tensor: world.unwrap_or(1),
        pipeline: 1,
        rank: rank.unwrap_or(0),
        master: f.master,
        port: f.port.unwrap_or(DEFAULT_PORT),
        from: source(f.tp.is_some() || f.rank.is_some(), read.is_some()),
        world_name: read.map(|n| n.world),
        rank_name: read.map(|n| n.rank),
    };
    // 5. bounds where a flag gave a value; alias-only values reach the
    // family's own check unchanged
    if (f.tp.is_some() || f.rank.is_some()) && out.rank >= out.tensor {
        return Err(Error::BadFlag);
    }
    Ok(out)
}

fn merged(flag: Option<u32>, alias: Option<u32>) -> Result<Option<u32>, Error> {
    if let (Some(flag), Some(alias)) = (flag, alias)
        && flag != alias
    {
        return Err(Error::Disagree);
    }
    Ok(flag.or(alias))
}

fn source(flags: bool, alias: bool) -> Source {
    match (flags, alias) {
        (true, true) => Source::Mixed,
        (true, false) => Source::Flags,
        (false, true) => Source::Alias,
        (false, false) => Source::Default,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Map<'a>(&'a [(&'a str, &'a str)]);

    impl Lookup for Map<'_> {
        fn get(&self, name: &str) -> Option<&str> {
            self.0.iter().find(|p| p.0 == name).map(|p| p.1)
        }
    }

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> Map<'a> {
        Map(pairs)
    }

    /// Mirrors `launch.zig:124`: flags alone, aliases alone and neither give
    /// today's places.
    #[test]
    fn flags_alone_aliases_alone_and_neither_give_todays_places() {
        let none = env(&[]);
        let flags = resolve(Flags { tp: Some(2), rank: Some(1), master: Some("10.0.0.1"), ..Flags::default() }, &none, Family::Glm).unwrap();
        assert_eq!(flags.tensor, 2);
        assert_eq!(flags.rank, 1);
        assert_eq!(flags.from, Source::Flags);
        assert_eq!(flags.port, DEFAULT_PORT);
        assert_eq!(flags.master, Some("10.0.0.1"));
        let alias = resolve(Flags::default(), &env(&[("TF_GLM_WORLD", "3"), ("TF_GLM_RANK", "2")]), Family::Glm).unwrap();
        assert_eq!(alias.tensor, 3);
        assert_eq!(alias.rank, 2);
        assert_eq!(alias.from, Source::Alias);
        assert_eq!(alias.world_name, Some("TF_GLM_WORLD"));
        assert_eq!(resolve(Flags::default(), &none, Family::Glm).err(), Some(Error::NoPlace));
        for fam in [Family::Minimax, Family::Nemotron, Family::Other] {
            let one = resolve(Flags::default(), &none, fam).unwrap();
            assert_eq!(one.tensor, 1);
            assert_eq!(one.rank, 0);
            assert_eq!(one.from, Source::Default);
        }
    }

    /// Mirrors `launch.zig:146`: aliases are read only for their own family.
    #[test]
    fn aliases_are_read_only_for_their_own_family() {
        let glm_env = env(&[("TF_GLM_WORLD", "2"), ("TF_GLM_RANK", "1")]);
        assert_eq!(resolve(Flags::default(), &glm_env, Family::Minimax).unwrap().tensor, 1);
        assert_eq!(resolve(Flags::default(), &glm_env, Family::Other).unwrap().tensor, 1);
        let mm = resolve(Flags::default(), &env(&[("TF_MINIMAX_WORLD", "2"), ("TF_MINIMAX_RANK", "1")]), Family::Minimax).unwrap();
        assert_eq!(mm.tensor, 2);
        let nm = resolve(Flags::default(), &env(&[("TF_NEMOTRON_WORLD", "2"), ("TF_NEMOTRON_RANK", "0")]), Family::Nemotron).unwrap();
        assert_eq!(nm.tensor, 2);
    }

    /// Mirrors `launch.zig:156`: a partial or malformed pair refuses, as the
    /// family readers did.
    #[test]
    fn a_partial_or_malformed_pair_refuses() {
        for fam in [Family::Glm, Family::Minimax, Family::Nemotron] {
            let n = names(fam).unwrap();
            assert_eq!(resolve(Flags::default(), &env(&[(n.world, "2")]), fam).err(), Some(Error::PartialAlias));
            assert_eq!(resolve(Flags::default(), &env(&[(n.rank, "0")]), fam).err(), Some(Error::PartialAlias));
            assert_eq!(resolve(Flags::default(), &env(&[(n.world, "two"), (n.rank, "0")]), fam).err(), Some(Error::BadAlias));
            assert_eq!(resolve(Flags::default(), &env(&[(n.world, "2"), (n.rank, "-1")]), fam).err(), Some(Error::BadAlias));
        }
    }

    /// Mirrors `launch.zig:166`: alias text parses as the family readers'
    /// parseInt did, a u32 in place of their usize.
    #[test]
    fn alias_text_parses_as_the_family_readers_did() {
        for fam in [Family::Glm, Family::Minimax, Family::Nemotron] {
            let n = names(fam).unwrap();
            assert_eq!(resolve(Flags::default(), &env(&[(n.world, "+2"), (n.rank, "0")]), fam).unwrap().tensor, 2);
            assert_eq!(resolve(Flags::default(), &env(&[(n.world, " 2"), (n.rank, "0")]), fam).err(), Some(Error::BadAlias));
            assert_eq!(resolve(Flags::default(), &env(&[(n.world, ""), (n.rank, "0")]), fam).err(), Some(Error::BadAlias));
            // above u32: today's usize readers parsed it, then refused it as
            // too many ranks; it refuses here instead
            assert_eq!(resolve(Flags::default(), &env(&[(n.world, "4294967296"), (n.rank, "0")]), fam).err(), Some(Error::BadAlias));
            let merged_rank = resolve(Flags { rank: Some(1), ..Flags::default() }, &env(&[(n.world, "2"), (n.rank, "1")]), fam).unwrap();
            assert_eq!(merged_rank.from, Source::Mixed);
            assert_eq!(resolve(Flags { tp: Some(4), ..Flags::default() }, &env(&[(n.world, "2"), (n.rank, "1")]), fam).err(), Some(Error::Disagree));
        }
    }

    /// Mirrors `launch.zig:180`: alias-only values out of bounds pass through
    /// to the family's own check.
    #[test]
    fn alias_only_values_out_of_bounds_pass_through() {
        let l = resolve(Flags::default(), &env(&[("TF_GLM_WORLD", "2"), ("TF_GLM_RANK", "2")]), Family::Glm).unwrap();
        assert_eq!(l.rank, 2);
        let z = resolve(Flags::default(), &env(&[("TF_GLM_WORLD", "0"), ("TF_GLM_RANK", "0")]), Family::Glm).unwrap();
        assert_eq!(z.tensor, 0);
    }

    /// Mirrors `launch.zig:187`: flags and aliases merge field by field and
    /// must agree.
    #[test]
    fn flags_and_aliases_merge_field_by_field_and_must_agree() {
        let pair = env(&[("TF_GLM_WORLD", "3"), ("TF_GLM_RANK", "2")]);
        let rank_only = resolve(Flags { rank: Some(2), ..Flags::default() }, &pair, Family::Glm).unwrap();
        assert_eq!(rank_only.tensor, 3);
        assert_eq!(rank_only.from, Source::Mixed);
        let master_only = resolve(Flags { master: Some("h"), port: Some(7), ..Flags::default() }, &pair, Family::Glm).unwrap();
        assert_eq!(master_only.tensor, 3);
        assert_eq!(master_only.port, 7);
        assert_eq!(master_only.from, Source::Alias);
        assert_eq!(resolve(Flags { tp: Some(3), rank: Some(2), ..Flags::default() }, &pair, Family::Glm).unwrap().tensor, 3);
        assert_eq!(resolve(Flags { tp: Some(2), ..Flags::default() }, &pair, Family::Glm).err(), Some(Error::Disagree));
        assert_eq!(resolve(Flags { rank: Some(1), ..Flags::default() }, &pair, Family::Glm).err(), Some(Error::Disagree));
    }

    /// Mirrors `launch.zig:201`: flag bounds, tp 1 to 64, rank below tp, pp 1
    /// until T8.
    #[test]
    fn flag_bounds_refuse() {
        let none = env(&[]);
        assert_eq!(resolve(Flags { tp: Some(64), rank: Some(63), ..Flags::default() }, &none, Family::Other).unwrap().tensor, 64);
        assert_eq!(resolve(Flags { tp: Some(0), ..Flags::default() }, &none, Family::Other).err(), Some(Error::BadFlag));
        assert_eq!(resolve(Flags { tp: Some(65), ..Flags::default() }, &none, Family::Other).err(), Some(Error::BadFlag));
        assert_eq!(resolve(Flags { tp: Some(2), rank: Some(2), ..Flags::default() }, &none, Family::Other).err(), Some(Error::BadFlag));
        assert_eq!(resolve(Flags { rank: Some(1), ..Flags::default() }, &none, Family::Other).err(), Some(Error::BadFlag));
        assert_eq!(resolve(Flags { pp: Some(2), ..Flags::default() }, &none, Family::Other).err(), Some(Error::PipelineNotServed));
        assert_eq!(resolve(Flags { pp: Some(0), ..Flags::default() }, &none, Family::Other).err(), Some(Error::BadFlag));
        assert_eq!(resolve(Flags { pp: Some(65), ..Flags::default() }, &none, Family::Other).err(), Some(Error::BadFlag));
        assert_eq!(resolve(Flags { pp: Some(1), ..Flags::default() }, &none, Family::Other).unwrap().pipeline, 1);
        assert_eq!(
            resolve(Flags { tp: Some(2), rank: Some(3), ..Flags::default() }, &env(&[("TF_GLM_WORLD", "4"), ("TF_GLM_RANK", "3")]), Family::Glm).err(),
            Some(Error::BadFlag)
        );
    }

    /// Mirrors `launch.zig:215`: a launch's mesh is its tensor group.
    #[test]
    fn a_launchs_mesh_is_its_tensor_group() {
        let m = resolve(Flags { tp: Some(3), rank: Some(2), ..Flags::default() }, &env(&[]), Family::Other).unwrap().mesh().unwrap();
        let g = m.group(crate::mesh::Axis::Tensor);
        assert_eq!(g.rank, 2);
        assert_eq!(g.world, 3);
    }
}
