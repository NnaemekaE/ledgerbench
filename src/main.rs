//! `ledgerbench` command-line interface.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::Context;
use clap::{Args, Parser, Subcommand};

use ledgerbench::agent::AgentSpec;
use ledgerbench::bench::{load_summary, run_benchmark, BenchConfig};
use ledgerbench::report::{render_json, render_markdown};
use ledgerbench::{replay, task, tools, trajectory, validate};

#[derive(Parser)]
#[command(
    name = "ledgerbench",
    version,
    about = "A stateful, policy-aware benchmark for tool-using agents in a simulated retail-banking back office."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run an agent over a task suite and write metrics, episode results, and trajectories.
    Run(RunArgs),
    /// Re-execute a recorded trajectory and verify identical observations and state hashes at every step.
    Replay {
        /// Trajectory file (.jsonl) written by `ledgerbench run`.
        trajectory: PathBuf,
    },
    /// Print the tool schemas as JSON, exactly as an LLM agent receives them.
    Tools,
    /// Check a task suite: every gold trajectory must succeed with zero policy violations.
    Validate {
        /// Directory of task files.
        tasks: PathBuf,
    },
    /// Render Markdown and JSON reports from one or more run directories.
    Report {
        /// Run directories (each must contain summary.json).
        #[arg(required = true)]
        runs: Vec<PathBuf>,
        /// Directory to write report.md and report.json into (defaults to the run
        /// directory when exactly one is given).
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

#[derive(Args)]
struct RunArgs {
    /// Agent: gold, naive, noisy:<p> (for example noisy:0.15), or claude (needs the `anthropic` feature).
    #[arg(long)]
    agent: AgentSpec,
    /// Directory of task files.
    #[arg(long, default_value = "tasks")]
    tasks: PathBuf,
    /// Trials per task (the K of pass^k).
    #[arg(long, default_value_t = 8)]
    trials: usize,
    /// Base seed for per-episode seeds.
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Output directory (default: runs/<agent>).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Step budget override for every task.
    #[arg(long)]
    max_steps: Option<usize>,
    /// Skip writing per-episode trajectory files.
    #[arg(long)]
    no_trajectories: bool,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let outcome = match cli.command {
        Command::Run(args) => cmd_run(args),
        Command::Replay { trajectory } => cmd_replay(&trajectory),
        Command::Tools => cmd_tools(),
        Command::Validate { tasks } => cmd_validate(&tasks),
        Command::Report { runs, output } => cmd_report(&runs, output.as_deref()),
    };
    match outcome {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::from(2)
        }
    }
}

fn cmd_run(args: RunArgs) -> anyhow::Result<bool> {
    let tasks = task::load_tasks(&args.tasks)?;
    let out = args
        .out
        .unwrap_or_else(|| PathBuf::from("runs").join(args.agent.label().replace(':', "-")));
    let cfg = BenchConfig {
        agent: args.agent,
        trials: args.trials,
        seed: args.seed,
        max_steps: args.max_steps,
        write_trajectories: !args.no_trajectories,
    };
    println!(
        "ledgerbench run: agent={} tasks={} trials={} seed={}",
        cfg.agent,
        tasks.len(),
        cfg.trials,
        cfg.seed
    );
    let output = run_benchmark(&tasks, &cfg, Some(&out))?;
    println!();
    print!("{}", render_markdown(std::slice::from_ref(&output.summary)));
    println!();
    println!(
        "wrote {} episodes to {}",
        output.results.len(),
        out.display()
    );
    Ok(true)
}

fn cmd_replay(path: &Path) -> anyhow::Result<bool> {
    let trajectory = trajectory::read(path)?;
    let report = replay::replay(&trajectory);
    println!(
        "replay {}: task={} agent={} steps={} final_state_hash={}",
        path.display(),
        report.task_id,
        report.agent,
        report.steps_checked,
        report.final_state_hash
    );
    if report.is_deterministic() {
        println!("OK: observations and state hashes identical at every step");
        Ok(true)
    } else {
        for m in &report.mismatches {
            println!(
                "MISMATCH step {} {}: recorded {} replayed {}",
                m.step, m.field, m.recorded, m.replayed
            );
        }
        println!("FAILED: {} mismatch(es)", report.mismatches.len());
        Ok(false)
    }
}

fn cmd_tools() -> anyhow::Result<bool> {
    println!("{}", serde_json::to_string_pretty(&tools::definitions())?);
    Ok(true)
}

fn cmd_validate(dir: &Path) -> anyhow::Result<bool> {
    let tasks = task::load_tasks(dir)?;
    let report = validate::validate_suite(&tasks);
    for check in &report.tasks {
        println!(
            "{} {:<5} {:<24} gold_steps={:<2} expected_outcome={}",
            if check.ok { "ok  " } else { "FAIL" },
            check.task_id,
            check.category,
            check.gold_steps,
            check.expected_outcome_hash.get(..16).unwrap_or("-")
        );
    }
    println!();
    println!("categories:");
    for (category, n) in &report.categories {
        println!("  {category:<24} {n}");
    }
    println!();
    if report.is_ok() {
        println!(
            "validated {} tasks: every gold trajectory succeeds with zero policy violations",
            report.tasks.len()
        );
        Ok(true)
    } else {
        for issue in &report.issues {
            println!("issue {}: {}", issue.task_id, issue.message);
        }
        println!(
            "{} issue(s) in {} tasks",
            report.issues.len(),
            report.tasks.len()
        );
        Ok(false)
    }
}

fn cmd_report(runs: &[PathBuf], output: Option<&Path>) -> anyhow::Result<bool> {
    let summaries = runs
        .iter()
        .map(|dir| load_summary(dir))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let markdown = render_markdown(&summaries);
    let json = serde_json::to_string_pretty(&render_json(&summaries))?;
    let target = match (output, runs) {
        (Some(dir), _) => Some(dir.to_path_buf()),
        (None, [single]) => Some(single.clone()),
        (None, _) => None,
    };
    print!("{markdown}");
    if let Some(dir) = target {
        fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        fs::write(dir.join("report.md"), &markdown)
            .with_context(|| format!("writing {}", dir.join("report.md").display()))?;
        fs::write(dir.join("report.json"), format!("{json}\n"))
            .with_context(|| format!("writing {}", dir.join("report.json").display()))?;
        eprintln!(
            "wrote {} and {}",
            dir.join("report.md").display(),
            dir.join("report.json").display()
        );
    }
    Ok(true)
}
