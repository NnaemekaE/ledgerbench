//! Determinism check: re-execute a recorded trajectory against a fresh
//! environment and compare every observation and state hash.

use serde::Serialize;

use crate::canonical::canonical_string;
use crate::policy::evaluate;
use crate::runner::EpisodeDriver;
use crate::trajectory::Trajectory;

/// A difference between the recording and the re-execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ReplayMismatch {
    /// Step index (0 for the initial state, `steps + 1` for the result record).
    pub step: usize,
    /// What differed.
    pub field: String,
    /// Recorded value.
    pub recorded: String,
    /// Re-executed value.
    pub replayed: String,
}

/// Outcome of a replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ReplayReport {
    /// Task id.
    pub task_id: String,
    /// Agent label.
    pub agent: String,
    /// Steps re-executed.
    pub steps_checked: usize,
    /// Final full state hash after re-execution.
    pub final_state_hash: String,
    /// Every difference found.
    pub mismatches: Vec<ReplayMismatch>,
}

impl ReplayReport {
    /// True when the re-execution matched the recording exactly.
    pub fn is_deterministic(&self) -> bool {
        self.mismatches.is_empty()
    }
}

/// Re-executes the recorded actions and compares observations, per-step state
/// hashes, the final state hash, and (when a result record exists) the policy
/// violations.
pub fn replay(trajectory: &Trajectory) -> ReplayReport {
    let header = &trajectory.header;
    let mut mismatches = Vec::new();
    let initial_hash = header.initial_state.full_hash();
    if initial_hash != header.initial_state_hash {
        mismatches.push(ReplayMismatch {
            step: 0,
            field: "initial_state_hash".into(),
            recorded: header.initial_state_hash.clone(),
            replayed: initial_hash,
        });
    }
    let mut driver =
        EpisodeDriver::from_parts(header.initial_state.clone(), header.task.user.clone());
    let opening = driver.opening();
    if opening != header.opening {
        mismatches.push(ReplayMismatch {
            step: 0,
            field: "opening".into(),
            recorded: json_text(&header.opening),
            replayed: json_text(&opening),
        });
    }
    for record in &trajectory.steps {
        let observation = driver.apply(record.action.clone());
        let state_hash = driver.env().state().full_hash();
        if observation != record.observation {
            mismatches.push(ReplayMismatch {
                step: record.step,
                field: "observation".into(),
                recorded: json_text(&record.observation),
                replayed: json_text(&observation),
            });
        }
        if state_hash != record.state_hash {
            mismatches.push(ReplayMismatch {
                step: record.step,
                field: "state_hash".into(),
                recorded: record.state_hash.clone(),
                replayed: state_hash,
            });
        }
    }
    let steps_checked = driver.steps();
    let trace = driver.finish(
        &header.task_id,
        crate::runner::Termination::AgentStopped,
        None,
    );
    let final_state_hash = trace.final_state.full_hash();
    if let Some(result) = &trajectory.result {
        let result_step = steps_checked + 1;
        if result.final_state_hash != final_state_hash {
            mismatches.push(ReplayMismatch {
                step: result_step,
                field: "final_state_hash".into(),
                recorded: result.final_state_hash.clone(),
                replayed: final_state_hash.clone(),
            });
        }
        let violations = evaluate(&header.task.user.customer_id, &trace.policy_steps);
        if violations != result.violations {
            mismatches.push(ReplayMismatch {
                step: result_step,
                field: "violations".into(),
                recorded: json_text(&result.violations),
                replayed: json_text(&violations),
            });
        }
    }
    ReplayReport {
        task_id: header.task_id.clone(),
        agent: header.agent.clone(),
        steps_checked,
        final_state_hash,
        mismatches,
    }
}

fn json_text<T: Serialize>(value: &T) -> String {
    serde_json::to_value(value)
        .map(|v| canonical_string(&v))
        .unwrap_or_else(|e| format!("<unserializable: {e}>"))
}
