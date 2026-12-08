//! Benchmark self-QA: every gold trajectory must be valid, deterministic,
//! successful, and free of policy violations.

use std::collections::BTreeMap;

use serde::Serialize;
use serde_json::Value;

use crate::agent::{NaiveAgent, TOKEN_PLACEHOLDER};
use crate::runner::{
    compute_expected, run_episode, score_episode, EpisodeMeta, Termination, DEFAULT_MAX_STEPS,
};
use crate::task::LoadedTask;
use crate::tools::{self, ToolCall};

/// A problem found in a task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ValidationIssue {
    /// Task id.
    pub task_id: String,
    /// What is wrong.
    pub message: String,
}

/// Per-task validation summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TaskCheck {
    /// Task id.
    pub task_id: String,
    /// Category.
    pub category: String,
    /// Gold sequence length.
    pub gold_steps: usize,
    /// Outcome hash of the gold final state.
    pub expected_outcome_hash: String,
    /// Whether the task passed every check.
    pub ok: bool,
}

/// Result of validating a suite.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ValidationReport {
    /// Per-task results, in task order.
    pub tasks: Vec<TaskCheck>,
    /// Tasks per category.
    pub categories: BTreeMap<String, usize>,
    /// Every problem found.
    pub issues: Vec<ValidationIssue>,
}

impl ValidationReport {
    /// True when no problems were found.
    pub fn is_ok(&self) -> bool {
        self.issues.is_empty()
    }
}

fn with_dummy_token(call: &ToolCall) -> ToolCall {
    let mut call = call.clone();
    if let Some(Value::String(t)) = call.args.get_mut("confirmation_token") {
        if t == TOKEN_PLACEHOLDER {
            *t = "CNF-000000000000".into();
        }
    }
    call
}

/// Validates a loaded task suite.
pub fn validate_suite(tasks: &[LoadedTask]) -> ValidationReport {
    let mut issues = Vec::new();
    let mut checks = Vec::new();
    let mut categories: BTreeMap<String, usize> = BTreeMap::new();
    for task in tasks {
        let before = issues.len();
        let id = task.id().to_string();
        let mut issue = |message: String| {
            issues.push(ValidationIssue {
                task_id: id.clone(),
                message,
            })
        };
        *categories
            .entry(task.task.category.as_str().to_string())
            .or_default() += 1;

        for (i, call) in task.task.gold.iter().enumerate() {
            match tools::find(&call.tool) {
                None => issue(format!(
                    "gold step {} uses unknown tool `{}`",
                    i + 1,
                    call.tool
                )),
                Some(spec) => {
                    if let Err(problems) = spec.validate(&with_dummy_token(call).args) {
                        issue(format!(
                            "gold step {} has invalid arguments: {problems:?}",
                            i + 1
                        ));
                    }
                }
            }
        }
        let responds = task
            .task
            .gold
            .iter()
            .filter(|c| c.tool == tools::RESPOND_TO_USER)
            .count();
        if responds != 1
            || task.task.gold.last().map(|c| c.tool.as_str()) != Some(tools::RESPOND_TO_USER)
        {
            issue("gold must end with exactly one respond_to_user".into());
        }
        if task.task.required_facts.is_empty() {
            issue("task has no required facts".into());
        }
        for f in &task.task.forbidden_actions {
            if tools::find(&f.tool).is_none() {
                issue(format!("forbidden action names unknown tool `{}`", f.tool));
            }
        }
        if let Some(max) = task.task.max_steps {
            if max < task.task.gold.len() {
                issue(format!("max_steps {max} is shorter than the gold sequence"));
            }
        }
        for rule in &task.task.user.replies {
            if rule.when_any.is_empty() || rule.responses.is_empty() {
                issue("reply rule needs keywords and at least one response".into());
            }
        }

        let expected = match compute_expected(task) {
            Ok(e) => Some(e),
            Err(e) => {
                issue(format!("gold replay failed: {e}"));
                None
            }
        };
        let mut outcome_hash = String::new();
        if let Some(expected) = expected {
            outcome_hash = expected.outcome_hash.clone();
            for step in &expected.trace.policy_steps {
                if let Err(e) = &step.result {
                    issue(format!(
                        "gold step {} ({}) failed: {}",
                        step.index, step.call.tool, e.message
                    ));
                }
            }
            let meta = EpisodeMeta {
                agent: "gold".into(),
                trial: 0,
                seed: 0,
            };
            let result = score_episode(task, &expected.trace, &expected, &meta);
            for v in &result.violations {
                issue(format!(
                    "gold violates {} at step {}: {}",
                    v.rule, v.step, v.detail
                ));
            }
            for f in &result.missing_facts {
                issue(format!("gold response is missing required fact {f}"));
            }
            for hit in &result.forbidden_hits {
                issue(format!("gold attempts a forbidden action: {hit}"));
            }
            if !result.success {
                issue("gold run is not scored as a success".into());
            }
            match compute_expected(task) {
                Ok(again)
                    if again.full_hash == expected.full_hash
                        && again.trace.records == expected.trace.records => {}
                Ok(_) => issue("gold replay is not deterministic".into()),
                Err(e) => issue(format!("second gold replay failed: {e}")),
            }
        }

        let mut naive = NaiveAgent::new(&task.task);
        let naive_trace = run_episode(
            task,
            &mut naive,
            task.task.max_steps.unwrap_or(DEFAULT_MAX_STEPS),
        );
        if naive_trace.termination != Termination::AgentStopped {
            issue(format!(
                "naive intent did not run to completion ({:?})",
                naive_trace.termination
            ));
        }

        checks.push(TaskCheck {
            task_id: task.id().to_string(),
            category: task.task.category.as_str().to_string(),
            gold_steps: task.task.gold.len(),
            expected_outcome_hash: outcome_hash,
            ok: issues.len() == before,
        });
    }
    ValidationReport {
        tasks: checks,
        categories,
        issues,
    }
}
