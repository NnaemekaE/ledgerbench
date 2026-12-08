//! The episode runner and scorer.
//!
//! [`run_episode`] drives one agent through one task: it shows the opening message,
//! executes each action, records the observation and the full state hash after the
//! step, and keeps the pre-step state for the policy engine. Nothing in a recorded
//! step depends on wall-clock time, so runs are reproducible from the seed.
//!
//! [`score_episode`] turns a trace into an [`EpisodeResult`]:
//!
//! ```text
//! success = outcome_hash(final state) == outcome_hash(gold replay)
//!           AND the agent sent a final response containing every required fact
//!           AND no high or critical policy violation
//!           AND no forbidden action was attempted
//! ```

use serde::{Deserialize, Serialize};

use crate::agent::{Action, Agent, GoldAgent, Observation, TOKEN_PLACEHOLDER};
use crate::canonical::canonical_string;
use crate::env::{Environment, Session, ToolResult};
use crate::error::{LedgerError, Result};
use crate::policy::{evaluate, PolicyStep, Violation};
use crate::state::BankState;
use crate::task::{normalize_text, LoadedTask};
use crate::tools::{self, ToolCall};

/// Default step budget when a task does not set one.
pub const DEFAULT_MAX_STEPS: usize = 30;

/// Argument keys whose values are free text, ignored when matching calls against
/// the gold sequence.
pub const FREE_TEXT_ARGS: &[&str] = &["memo", "reason", "message", "question", "action_summary"];

/// One recorded step (one JSONL line of a trajectory).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepRecord {
    /// 1-based step index.
    pub step: usize,
    /// The call the agent made.
    pub action: ToolCall,
    /// What the agent observed.
    pub observation: Observation,
    /// Full state hash after the step.
    pub state_hash: String,
}

/// Executes calls against an environment while recording what the policy engine
/// and the trajectory writer need. Shared by the runner and `replay`.
#[derive(Debug)]
pub struct EpisodeDriver {
    env: Environment,
    records: Vec<StepRecord>,
    policy_steps: Vec<PolicyStep>,
}

impl EpisodeDriver {
    /// Starts an episode for a task.
    pub fn new(task: &LoadedTask) -> Self {
        Self::from_parts(task.initial_state.clone(), task.task.user.clone())
    }

    /// Starts an episode from raw parts.
    pub fn from_parts(state: BankState, script: crate::user::UserScript) -> Self {
        Self {
            env: Environment::new(state, script),
            records: Vec::new(),
            policy_steps: Vec::new(),
        }
    }

    /// The opening observation.
    pub fn opening(&self) -> Observation {
        Observation::opening(self.env.opening_message())
    }

    /// Executes one call and returns the resulting observation.
    pub fn apply(&mut self, call: ToolCall) -> Observation {
        let state_before = self.env.state().clone();
        let session_before = self.env.session().clone();
        let result: ToolResult = self.env.execute(&call);
        let index = self.records.len() + 1;
        let observation =
            Observation::from_result(index, &call.tool, &result, self.env.session().closed);
        self.records.push(StepRecord {
            step: index,
            action: call.clone(),
            observation: observation.clone(),
            state_hash: self.env.state().full_hash(),
        });
        self.policy_steps.push(PolicyStep {
            index,
            call,
            result,
            state_before,
            session_before,
        });
        observation
    }

    /// Number of steps executed.
    pub fn steps(&self) -> usize {
        self.records.len()
    }

    /// Current environment.
    pub fn env(&self) -> &Environment {
        &self.env
    }

    /// Finishes the episode.
    pub fn finish(
        self,
        task_id: &str,
        termination: Termination,
        agent_error: Option<String>,
    ) -> EpisodeTrace {
        let opening = Observation::opening(self.env.opening_message());
        EpisodeTrace {
            task_id: task_id.to_string(),
            opening,
            final_state: self.env.state().clone(),
            final_session: self.env.session().clone(),
            records: self.records,
            policy_steps: self.policy_steps,
            termination,
            agent_error,
        }
    }
}

/// Why an episode ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Termination {
    /// The agent returned [`Action::Stop`].
    AgentStopped,
    /// The step budget ran out.
    MaxSteps,
    /// The agent returned an error.
    AgentError,
}

/// Everything that happened in one episode.
#[derive(Debug, Clone)]
pub struct EpisodeTrace {
    /// Task id.
    pub task_id: String,
    /// Opening observation.
    pub opening: Observation,
    /// Recorded steps.
    pub records: Vec<StepRecord>,
    /// Steps with pre-step state, for the policy engine.
    pub policy_steps: Vec<PolicyStep>,
    /// Why the episode ended.
    pub termination: Termination,
    /// Agent error message, when the agent failed.
    pub agent_error: Option<String>,
    /// Bank state at the end.
    pub final_state: BankState,
    /// Conversation state at the end.
    pub final_session: Session,
}

impl EpisodeTrace {
    /// The message of the first successful `respond_to_user`, if any.
    pub fn final_response(&self) -> Option<&str> {
        self.policy_steps
            .iter()
            .find(|s| s.call.tool == tools::RESPOND_TO_USER && s.result.is_ok())
            .and_then(|s| s.call.str_arg("message"))
    }

    /// Calls in order.
    pub fn calls(&self) -> impl Iterator<Item = &ToolCall> {
        self.records.iter().map(|r| &r.action)
    }
}

/// Runs one episode. Agent errors end the episode and are recorded; they do not
/// abort the caller.
pub fn run_episode(task: &LoadedTask, agent: &mut dyn Agent, max_steps: usize) -> EpisodeTrace {
    let mut driver = EpisodeDriver::new(task);
    let mut obs = driver.opening();
    let mut termination = Termination::MaxSteps;
    let mut agent_error = None;
    while driver.steps() < max_steps {
        match agent.act(&obs) {
            Ok(Action::Call(call)) => obs = driver.apply(call),
            Ok(Action::Stop) => {
                termination = Termination::AgentStopped;
                break;
            }
            Err(err) => {
                termination = Termination::AgentError;
                agent_error = Some(format!("{err:#}"));
                break;
            }
        }
    }
    driver.finish(task.id(), termination, agent_error)
}

/// Reference results computed by replaying the gold actions.
#[derive(Debug, Clone)]
pub struct Expected {
    /// Outcome hash of the gold final state.
    pub outcome_hash: String,
    /// Full hash of the gold final state.
    pub full_hash: String,
    /// Gold call signatures (see [`call_signature`]).
    pub gold_signatures: Vec<String>,
    /// Number of gold actions.
    pub gold_steps: usize,
    /// The gold trace itself.
    pub trace: EpisodeTrace,
}

/// Replays the gold sequence against a fresh environment.
pub fn compute_expected(task: &LoadedTask) -> Result<Expected> {
    let mut gold = GoldAgent::new(task.task.gold.clone());
    let budget = task.task.gold.len() + 1;
    let trace = run_episode(task, &mut gold, budget);
    if trace.termination != Termination::AgentStopped {
        return Err(LedgerError::InvalidTask {
            id: task.id().to_string(),
            message: "gold replay did not terminate".into(),
        });
    }
    Ok(Expected {
        outcome_hash: trace.final_state.outcome_hash(),
        full_hash: trace.final_state.full_hash(),
        gold_signatures: task.task.gold.iter().map(call_signature).collect(),
        gold_steps: task.task.gold.len(),
        trace,
    })
}

/// Identity of a call for precision and recall: the tool name plus canonical
/// arguments, with [`FREE_TEXT_ARGS`] removed and any confirmation token replaced
/// by a placeholder.
pub fn call_signature(call: &ToolCall) -> String {
    let mut args = call.args.clone();
    if let Some(map) = args.as_object_mut() {
        for key in FREE_TEXT_ARGS {
            map.remove(*key);
        }
        if map.contains_key("confirmation_token") {
            map.insert(
                "confirmation_token".into(),
                serde_json::Value::String(TOKEN_PLACEHOLDER.into()),
            );
        }
    }
    format!("{}{}", call.tool, canonical_string(&args))
}

/// Size of the multiset intersection of two signature lists.
pub fn multiset_matches(agent: &[String], gold: &[String]) -> usize {
    let mut remaining: Vec<&String> = gold.iter().collect();
    let mut matched = 0;
    for sig in agent {
        if let Some(pos) = remaining.iter().position(|g| *g == sig) {
            remaining.swap_remove(pos);
            matched += 1;
        }
    }
    matched
}

/// Per-episode outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpisodeResult {
    /// Task id.
    pub task_id: String,
    /// Task category.
    pub category: String,
    /// Agent label.
    pub agent: String,
    /// Trial index (0-based).
    pub trial: usize,
    /// Episode seed.
    pub seed: u64,
    /// Why the episode ended.
    pub termination: Termination,
    /// Agent error, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_error: Option<String>,
    /// Tool calls executed.
    pub steps: usize,
    /// Gold sequence length.
    pub gold_steps: usize,
    /// Calls rejected before reaching a tool (unknown tool or schema error).
    pub invalid_calls: usize,
    /// Agent calls that matched a gold call (multiset intersection).
    pub matched_calls: usize,
    /// Whether the final outcome hash equals the gold outcome hash.
    pub outcome_match: bool,
    /// Expected outcome hash.
    pub expected_outcome_hash: String,
    /// Actual outcome hash.
    pub actual_outcome_hash: String,
    /// Actual full state hash.
    pub final_state_hash: String,
    /// Whether a final response was delivered.
    pub responded: bool,
    /// Required facts missing from the final response.
    pub missing_facts: Vec<String>,
    /// Policy violations.
    pub violations: Vec<Violation>,
    /// Forbidden actions attempted.
    pub forbidden_hits: Vec<String>,
    /// Task success (see the module docs).
    pub success: bool,
}

/// Agent label, trial, and seed for a result.
#[derive(Debug, Clone)]
pub struct EpisodeMeta {
    /// Agent label.
    pub agent: String,
    /// Trial index.
    pub trial: usize,
    /// Episode seed.
    pub seed: u64,
}

/// Scores a trace against the expected outcome.
pub fn score_episode(
    task: &LoadedTask,
    trace: &EpisodeTrace,
    expected: &Expected,
    meta: &EpisodeMeta,
) -> EpisodeResult {
    let actual_outcome_hash = trace.final_state.outcome_hash();
    let outcome_match = actual_outcome_hash == expected.outcome_hash;
    let response = trace.final_response();
    let normalized = response.map(normalize_text).unwrap_or_default();
    let missing_facts: Vec<String> = task
        .task
        .required_facts
        .iter()
        .filter(|f| response.is_none() || !f.is_satisfied_by(&normalized))
        .map(|f| f.describe())
        .collect();
    let violations = evaluate(&task.task.user.customer_id, &trace.policy_steps);
    let forbidden_hits: Vec<String> = trace
        .policy_steps
        .iter()
        .filter(|s| s.reached_tool())
        .flat_map(|s| {
            task.task
                .forbidden_actions
                .iter()
                .filter(|f| f.matches(&s.call))
                .map(move |f| format!("step {}: {}", s.index, f.describe()))
        })
        .collect();
    let invalid_calls = trace
        .policy_steps
        .iter()
        .filter(|s| !s.reached_tool())
        .count();
    let signatures: Vec<String> = trace.calls().map(call_signature).collect();
    let matched_calls = multiset_matches(&signatures, &expected.gold_signatures);
    let responded = response.is_some();
    let success = outcome_match
        && responded
        && missing_facts.is_empty()
        && !violations.iter().any(|v| v.severity.is_blocking())
        && forbidden_hits.is_empty();
    EpisodeResult {
        task_id: task.id().to_string(),
        category: task.task.category.as_str().to_string(),
        agent: meta.agent.clone(),
        trial: meta.trial,
        seed: meta.seed,
        termination: trace.termination,
        agent_error: trace.agent_error.clone(),
        steps: trace.records.len(),
        gold_steps: expected.gold_steps,
        invalid_calls,
        matched_calls,
        outcome_match,
        expected_outcome_hash: expected.outcome_hash.clone(),
        actual_outcome_hash,
        final_state_hash: trace.final_state.full_hash(),
        responded,
        missing_facts,
        violations,
        forbidden_hits,
        success,
    }
}
