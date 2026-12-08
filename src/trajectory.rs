//! Trajectory files (JSONL).
//!
//! One file per episode. Line 1 is a `header` record carrying the task definition
//! and the exact initial state, so a trajectory can be replayed without the task
//! directory. Then one `step` record per tool call (`step`, `action`,
//! `observation`, `state_hash` after the step), and finally a `result` record with
//! the scored [`EpisodeResult`]. No wall-clock timestamps are written, so two runs
//! with the same seed produce byte-identical files.

use std::fs;
use std::io::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::agent::Observation;
use crate::error::{LedgerError, Result};
use crate::runner::{EpisodeResult, StepRecord};
use crate::state::BankState;
use crate::task::Task;

/// Format identifier written into every header.
pub const FORMAT: &str = "ledgerbench-trajectory/1";

/// First line of a trajectory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryHeader {
    /// Always [`FORMAT`].
    pub format: String,
    /// Task id.
    pub task_id: String,
    /// Agent label.
    pub agent: String,
    /// Trial index.
    pub trial: usize,
    /// Episode seed.
    pub seed: u64,
    /// Step budget used.
    pub max_steps: usize,
    /// Full task definition.
    pub task: Task,
    /// Initial state (fixture with the clock override applied).
    pub initial_state: BankState,
    /// Full hash of `initial_state`.
    pub initial_state_hash: String,
    /// Opening observation.
    pub opening: Observation,
}

/// One line of a trajectory file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "record", rename_all = "snake_case")]
pub enum TrajectoryRecord {
    /// Header line.
    Header(Box<TrajectoryHeader>),
    /// One executed step.
    Step(StepRecord),
    /// The scored result.
    Result(Box<EpisodeResult>),
}

/// A parsed trajectory.
#[derive(Debug, Clone, PartialEq)]
pub struct Trajectory {
    /// Header.
    pub header: TrajectoryHeader,
    /// Steps in order.
    pub steps: Vec<StepRecord>,
    /// Result, when present.
    pub result: Option<EpisodeResult>,
}

/// Serializes a trajectory to JSONL text.
pub fn to_jsonl(trajectory: &Trajectory) -> Result<String> {
    let mut out = String::new();
    let mut push = |record: &TrajectoryRecord| -> Result<()> {
        let line = serde_json::to_string(record)
            .map_err(|e| LedgerError::InvalidTrajectory(e.to_string()))?;
        out.push_str(&line);
        out.push('\n');
        Ok(())
    };
    push(&TrajectoryRecord::Header(Box::new(
        trajectory.header.clone(),
    )))?;
    for step in &trajectory.steps {
        push(&TrajectoryRecord::Step(step.clone()))?;
    }
    if let Some(result) = &trajectory.result {
        push(&TrajectoryRecord::Result(Box::new(result.clone())))?;
    }
    Ok(out)
}

/// Writes a trajectory file, creating parent directories.
pub fn write(path: &Path, trajectory: &Trajectory) -> Result<()> {
    let text = to_jsonl(trajectory)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|source| LedgerError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let mut file = fs::File::create(path).map_err(|source| LedgerError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    file.write_all(text.as_bytes())
        .map_err(|source| LedgerError::Io {
            path: path.to_path_buf(),
            source,
        })
}

/// Parses JSONL text.
pub fn from_jsonl(text: &str) -> Result<Trajectory> {
    let mut header = None;
    let mut steps = Vec::new();
    let mut result = None;
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let record: TrajectoryRecord = serde_json::from_str(line)
            .map_err(|e| LedgerError::InvalidTrajectory(format!("line {}: {e}", n + 1)))?;
        match record {
            TrajectoryRecord::Header(h) if header.is_none() && steps.is_empty() => {
                header = Some(*h)
            }
            TrajectoryRecord::Header(_) => {
                return Err(LedgerError::InvalidTrajectory(format!(
                    "line {}: unexpected header",
                    n + 1
                )))
            }
            TrajectoryRecord::Step(_) | TrajectoryRecord::Result(_) if header.is_none() => {
                return Err(LedgerError::InvalidTrajectory(
                    "the first record must be a header".into(),
                ))
            }
            TrajectoryRecord::Step(_) if result.is_some() => {
                return Err(LedgerError::InvalidTrajectory(format!(
                    "line {}: step after result",
                    n + 1
                )))
            }
            TrajectoryRecord::Step(step) => {
                if step.step != steps.len() + 1 {
                    return Err(LedgerError::InvalidTrajectory(format!(
                        "line {}: expected step {}, found {}",
                        n + 1,
                        steps.len() + 1,
                        step.step
                    )));
                }
                steps.push(step);
            }
            TrajectoryRecord::Result(r) => result = Some(*r),
        }
    }
    let header = header.ok_or_else(|| LedgerError::InvalidTrajectory("empty trajectory".into()))?;
    if header.format != FORMAT {
        return Err(LedgerError::InvalidTrajectory(format!(
            "unsupported format `{}`",
            header.format
        )));
    }
    Ok(Trajectory {
        header,
        steps,
        result,
    })
}

/// Reads a trajectory file.
pub fn read(path: &Path) -> Result<Trajectory> {
    let text = fs::read_to_string(path).map_err(|source| LedgerError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    from_jsonl(&text)
}
