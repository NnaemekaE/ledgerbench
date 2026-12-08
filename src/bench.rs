//! Running an agent over a task suite and writing the results.
//!
//! Output layout under the run directory:
//!
//! ```text
//! <out>/summary.json                          RunSummary (metrics)
//! <out>/episodes.jsonl                        one EpisodeResult per line
//! <out>/report.md                             Markdown report for this run
//! <out>/trajectories/<task>/trial-<k>.jsonl   replayable trajectories
//! ```

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Context;

use crate::agent::{derive_seed, AgentSpec};
use crate::metrics::{summarize, RunSummary};
use crate::report::render_markdown;
use crate::runner::{
    compute_expected, run_episode, score_episode, EpisodeMeta, EpisodeResult, DEFAULT_MAX_STEPS,
};
use crate::task::LoadedTask;
use crate::trajectory::{self, Trajectory, TrajectoryHeader, FORMAT};

/// Run configuration.
#[derive(Debug, Clone)]
pub struct BenchConfig {
    /// Agent to run.
    pub agent: AgentSpec,
    /// Trials per task (the K of pass^k).
    pub trials: usize,
    /// Base seed; episode seeds derive from it, the task id, and the trial.
    pub seed: u64,
    /// Step budget override for every task.
    pub max_steps: Option<usize>,
    /// Whether to write per-episode trajectory files.
    pub write_trajectories: bool,
}

/// Results of a run.
#[derive(Debug, Clone)]
pub struct BenchOutput {
    /// Per-episode results, task-major then trial order.
    pub results: Vec<EpisodeResult>,
    /// Aggregate metrics.
    pub summary: RunSummary,
}

/// Runs the agent over every task for `trials` trials. When `out_dir` is given,
/// writes the summary, episodes, report, and (optionally) trajectories there.
pub fn run_benchmark(
    tasks: &[LoadedTask],
    cfg: &BenchConfig,
    out_dir: Option<&Path>,
) -> anyhow::Result<BenchOutput> {
    if cfg.trials == 0 {
        anyhow::bail!("trials must be at least 1");
    }
    cfg.agent.preflight()?;
    let label = cfg.agent.label();
    let mut results = Vec::with_capacity(tasks.len() * cfg.trials);
    for task in tasks {
        let expected = compute_expected(task)
            .with_context(|| format!("computing the expected outcome of {}", task.id()))?;
        let max_steps = cfg
            .max_steps
            .or(task.task.max_steps)
            .unwrap_or(DEFAULT_MAX_STEPS);
        for trial in 0..cfg.trials {
            let seed = derive_seed(cfg.seed, task.id(), trial);
            let mut agent = cfg.agent.build(task, seed)?;
            let trace = run_episode(task, agent.as_mut(), max_steps);
            let meta = EpisodeMeta {
                agent: label.clone(),
                trial,
                seed,
            };
            let result = score_episode(task, &trace, &expected, &meta);
            if let (Some(dir), true) = (out_dir, cfg.write_trajectories) {
                let trajectory = Trajectory {
                    header: TrajectoryHeader {
                        format: FORMAT.to_string(),
                        task_id: task.id().to_string(),
                        agent: label.clone(),
                        trial,
                        seed,
                        max_steps,
                        task: task.task.clone(),
                        initial_state_hash: task.initial_state.full_hash(),
                        initial_state: task.initial_state.clone(),
                        opening: trace.opening.clone(),
                    },
                    steps: trace.records.clone(),
                    result: Some(result.clone()),
                };
                trajectory::write(&trajectory_path(dir, task.id(), trial), &trajectory)?;
            }
            results.push(result);
        }
    }
    let summary = summarize(&label, cfg.seed, cfg.trials, &results);
    if let Some(dir) = out_dir {
        write_outputs(dir, &results, &summary)?;
    }
    Ok(BenchOutput { results, summary })
}

/// Path of one trajectory file.
pub fn trajectory_path(out_dir: &Path, task_id: &str, trial: usize) -> PathBuf {
    out_dir
        .join("trajectories")
        .join(task_id)
        .join(format!("trial-{trial}.jsonl"))
}

fn write_outputs(
    dir: &Path,
    results: &[EpisodeResult],
    summary: &RunSummary,
) -> anyhow::Result<()> {
    fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let mut episodes = String::new();
    for r in results {
        episodes.push_str(&serde_json::to_string(r)?);
        episodes.push('\n');
    }
    fs::write(dir.join("episodes.jsonl"), episodes)
        .with_context(|| format!("writing episodes in {}", dir.display()))?;
    let mut json = serde_json::to_string_pretty(summary)?;
    json.push('\n');
    fs::write(dir.join("summary.json"), json)
        .with_context(|| format!("writing summary in {}", dir.display()))?;
    fs::write(
        dir.join("report.md"),
        render_markdown(std::slice::from_ref(summary)),
    )
    .with_context(|| format!("writing report in {}", dir.display()))?;
    Ok(())
}

/// Loads `summary.json` from a run directory.
pub fn load_summary(dir: &Path) -> anyhow::Result<RunSummary> {
    let path = dir.join("summary.json");
    let text = fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}
