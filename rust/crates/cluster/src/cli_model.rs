//! A cluster file's model planned over its nodes: inventories, the
//! tensor table, the MLA split, budgets and admission.
//!
//! Port of `zig/src/cluster/cli_model.zig` (106 lines).

use crate::admission;
use crate::budget;
use crate::checkpoint;
use crate::config;
use crate::estimate;
use crate::launch;
use crate::model;
use crate::node;
use crate::plan;
use crate::traffic;
use std::path::Path;

/// The planning inputs (upstream cli_model.zig:16 Source — the runner
/// rides the port's trait).
pub struct Source<'a> {
    pub runner: &'a mut dyn launch::Runner,
    /// Probe every node over the runner (ssh, or saved probes); else use
    /// the file's declared chip and memory.
    pub live: bool,
    /// config.json and the Hub file list for planning before download
    /// (kimi_linear); glm_moe_dsa needs only the config.
    pub shape_path: Option<&'a str>,
    pub files_path: Option<&'a str>,
}

/// The planning's failures (upstream's error shapes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CliModelError {
    MemoryUnknown,
    FileListNeeded,
    EstimateUnsupported,
    NoModelPath,
    BadLayout,
}

/// Inventories for `names`: probed, or from the file's declared chip,
/// memory and GPU limit (upstream cli_model.zig:28 inventories).
pub fn inventories(
    src: &mut Source,
    c: &config::Config,
    names: &[String],
) -> Result<Vec<node::Inventory>, std::io::Error> {
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let Some(ix) = c.find(name) else {
            return Err(std::io::Error::other("unknown node"));
        };
        let n = &c.nodes[ix];
        if src.live {
            out.push(launch::inventory(src.runner, c, n, false)?);
            continue;
        }
        let Some(memory) = n.memory else {
            return Err(std::io::Error::other("memory unknown"));
        };
        let chip = n.chip.as_deref().unwrap_or("");
        let mut inv = node::Inventory {
            id: node::id_from(name.as_bytes()),
            name: node::Name::of(name),
            backend: n.backend,
            chip: node::Name::of(chip),
            memory,
            gpu_limit: n.gpu_limit.unwrap_or_else(|| node::gpu_limit_for(memory, 0)),
            bandwidth: node::bandwidth_of(chip.as_bytes()),
            unified: n.backend == node::Backend::Metal,
            ..node::Inventory::default()
        };
        if chip.contains("M3 Ultra") {
            inv.gpu_cores = 80;
        }
        out.push(inv);
    }
    Ok(out)
}

/// The planned model (upstream cli_model.zig:44 Planned).
pub struct Planned {
    pub shape: model::Shape,
    pub ck: checkpoint::Checkpoint,
    pub p: plan::Plan,
    pub needs: Vec<budget::Need>,
    pub fits: Vec<budget::Fit>,
    /// The MLA split was the file's, or admission chose it.
    pub chosen: bool,
}

/// The model's tensor table: its folder on this host, or its config (and
/// Hub file list) before download (upstream cli_model.zig:55 table — the
/// (shape, checkpoint) pair).
fn table(src: &Source, m: &config::Model) -> Result<(model::Shape, checkpoint::Checkpoint), CliModelError> {
    if let Some(path) = src.shape_path {
        let text = std::fs::read_to_string(path).map_err(|_| CliModelError::NoModelPath)?;
        let shape = model::from_config(&text).map_err(|_| CliModelError::NoModelPath)?;
        if shape.family == "glm_moe_dsa" {
            let ck = estimate::glm(&shape);
            return Ok((shape, ck));
        }
        let Some(files_path) = src.files_path else {
            return Err(CliModelError::FileListNeeded);
        };
        let text = std::fs::read_to_string(files_path).map_err(|_| CliModelError::FileListNeeded)?;
        let files = estimate::manifest(&text).map_err(|_| CliModelError::FileListNeeded)?;
        if shape.family != "kimi_linear" {
            return Err(CliModelError::EstimateUnsupported);
        }
        return estimate::kimi(&shape, &files)
            .map(|ck| (shape, ck))
            .map_err(|_| CliModelError::BadLayout);
    }
    let dir = m
        .path_for(&m.nodes[0])
        .ok_or(CliModelError::NoModelPath)?;
    let text = std::fs::read_to_string(Path::new(dir).join("config.json"))
        .map_err(|_| CliModelError::NoModelPath)?;
    let shape = model::from_config(&text).map_err(|_| CliModelError::NoModelPath)?;
    let ck = checkpoint::load(dir).map_err(|e| match e {
        checkpoint::CheckpointError::Inconsistent => CliModelError::BadLayout,
        _ => CliModelError::NoModelPath,
    })?;
    Ok((shape, ck))
}

/// Plan `m` over `invs`; an "auto" expert degree or MLA split takes
/// admission's choice by fit, then round cost (upstream cli_model.zig:71
/// planModel).
pub fn plan_model(
    src: &Source,
    m: &config::Model,
    invs: &[node::Inventory],
) -> Result<Planned, CliModelError> {
    let (shape, ck) = table(src, m)?;
    let splits: &[plan::MlaSplit] = if let Some(x) = m.mla {
        &[x]
    } else if shape.count(model::Attention::Mla) == 0 {
        &[plan::MlaSplit::Heads]
    } else {
        &[plan::MlaSplit::Heads, plan::MlaSplit::Streams]
    };
    let expert_choices: &[u32] = if m.layout.expert != 0 || shape.experts == 0 {
        &[m.layout.expert]
    } else {
        &[0, 1]
    };
    let mut plans: Vec<plan::Plan> = Vec::new();
    let mut needs: Vec<Vec<budget::Need>> = Vec::new();
    for e in expert_choices {
        for mla in splits {
            let mut opts = m.options();
            opts.layout.expert = *e;
            opts.mla = *mla;
            let Ok(p) = plan::plan(&ck, &shape, invs, opts) else {
                continue;
            };
            needs.push(budget::needs(&p, &ck, &shape));
            plans.push(p);
        }
    }
    if plans.is_empty() {
        return Err(CliModelError::BadLayout);
    }
    let cands: Vec<admission::Candidate> = plans
        .iter()
        .zip(needs.iter())
        .map(|(p, n)| admission::Candidate { p, ns: n })
        .collect();
    let i = admission::best(&cands, &shape, traffic::TB5_POLLED);
    let p = &plans[i];
    Ok(Planned {
        shape,
        ck,
        p: p.clone(),
        needs: needs[i].clone(),
        fits: budget::fits(p, &needs[i]),
        chosen: plans.len() > 1,
    })
}

/// What admission allows under the plan: streams at the model's context,
/// context at its streams, rows and prompt rows a round (upstream
/// cli_model.zig:99 summary — the port's owned String).
pub fn summary(pl: &Planned, m: &config::Model) -> String {
    let o = &pl.p.opts;
    let most = admission::max_streams(&pl.p, &pl.needs, &pl.shape, o.context);
    let longest = admission::max_context(&pl.p, &pl.needs, &pl.shape, o.streams);
    let chunk = if m.chunk > 0 {
        m.chunk
    } else {
        admission::chunk_rows(
            &pl.p,
            &pl.needs,
            &pl.shape,
            o.streams,
            o.context,
            0.5,
            traffic::TB5_POLLED,
        )
    };
    let experts = if pl.shape.experts == 0 {
        "no experts"
    } else if pl.p.layout.expert == 1 {
        "experts split"
    } else {
        "experts spread"
    };
    let mla = match o.mla {
        plan::MlaSplit::Heads => "heads",
        plan::MlaSplit::Streams => "streams",
    };
    format!(
        "admission: {}, MLA by {}{}; {} streams fit at {}k context ({} planned); {} streams fit {}k each; prompt rows a round {} (+50% round time at {} decode rows)\n",
        experts,
        mla,
        if pl.chosen { " (chosen)" } else { "" },
        most,
        o.context / 1024,
        o.streams,
        o.streams,
        longest / 1024,
        chunk,
        o.streams
    )
}
