//! Metrics and their formulas.
//!
//! Let a run cover tasks `t = 1..T`, each with `n` seeded trials, and let `c_t` be
//! the number of successful trials of task `t`.
//!
//! * **pass^k** (Yao et al., 2024, tau-bench): the probability that `k` trials
//!   drawn without replacement from the `n` are all successful, averaged over
//!   tasks, using the unbiased estimator
//!   `pass^k = (1/T) * sum_t C(c_t, k) / C(n, k)` for `k = 1..n`.
//!   pass^1 equals the mean success rate; pass^k falls as k grows unless the agent
//!   is reliable.
//! * **Tool-call precision / recall**: calls are compared as signatures (tool name
//!   plus canonical arguments, free text removed). With `m` the multiset
//!   intersection of agent calls and gold calls in an episode, precision is
//!   `sum m / sum agent_calls` and recall is `sum m / sum gold_calls`, both
//!   micro-averaged over episodes.
//! * **Invalid-call rate**: calls rejected before reaching a tool (unknown tool or
//!   schema error) divided by all calls.
//! * **Violations per episode**: violation count divided by episodes, overall, per
//!   rule, and per severity.
//! * **Efficiency ratio**: mean over episodes of `steps / gold_steps`.
//! * **Outcome match rate**: share of episodes whose final outcome hash equals the
//!   gold outcome hash (state correctness alone, ignoring policy).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::policy::{Severity, RULES};
use crate::runner::EpisodeResult;

/// Binomial coefficient `C(n, k)`, or `None` on overflow.
pub fn binomial(n: u64, k: u64) -> Option<u128> {
    if k > n {
        return Some(0);
    }
    let k = k.min(n - k);
    let mut acc: u128 = 1;
    for i in 0..k {
        acc = acc.checked_mul(u128::from(n - i))? / u128::from(i + 1);
    }
    Some(acc)
}

/// Unbiased pass^k estimate for one task: `C(c, k) / C(n, k)`. Returns `None`
/// when `k` is 0, `k > n`, or `c > n`.
pub fn pass_hat_k(n: usize, c: usize, k: usize) -> Option<f64> {
    if k == 0 || k > n || c > n {
        return None;
    }
    if c < k {
        return Some(0.0);
    }
    let mut ratio = 1.0f64;
    for i in 0..k {
        ratio *= (c - i) as f64 / (n - i) as f64;
    }
    Some(ratio)
}

/// Mean of [`pass_hat_k`] over tasks given `(n, c)` pairs.
pub fn suite_pass_hat_k(counts: &[(usize, usize)], k: usize) -> Option<f64> {
    if counts.is_empty() {
        return None;
    }
    let mut total = 0.0;
    for &(n, c) in counts {
        total += pass_hat_k(n, c, k)?;
    }
    Some(total / counts.len() as f64)
}

/// pass^k at one k.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PassHatK {
    /// k.
    pub k: usize,
    /// Estimate.
    pub value: f64,
}

/// Violation statistics for one rule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuleStat {
    /// Rule title.
    pub title: String,
    /// Rule severity.
    pub severity: Severity,
    /// Total violations.
    pub count: usize,
    /// Violations per episode.
    pub per_episode: f64,
    /// Share of episodes with at least one violation of this rule.
    pub episode_rate: f64,
}

/// Results for one category.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoryStat {
    /// Tasks in the category.
    pub tasks: usize,
    /// Episodes in the category.
    pub episodes: usize,
    /// Success rate (pass^1).
    pub success_rate: f64,
    /// pass^k at the largest k (the trial count).
    pub pass_hat_max_k: f64,
}

/// Results for one task.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskStat {
    /// Task id.
    pub task_id: String,
    /// Category.
    pub category: String,
    /// Trials.
    pub trials: usize,
    /// Successful trials.
    pub successes: usize,
    /// Trials whose outcome hash matched.
    pub outcome_matches: usize,
    /// Rules violated in any trial.
    pub rules_violated: Vec<String>,
}

/// Aggregate results of one run (one agent over the suite).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunSummary {
    /// Agent label.
    pub agent: String,
    /// Base seed.
    pub seed: u64,
    /// Trials per task.
    pub trials: usize,
    /// Tasks.
    pub tasks: usize,
    /// Episodes.
    pub episodes: usize,
    /// Share of successful episodes.
    pub success_rate: f64,
    /// Share of episodes whose outcome hash matched.
    pub outcome_match_rate: f64,
    /// pass^k for k = 1..trials.
    pub pass_hat_k: Vec<PassHatK>,
    /// Tool-call precision.
    pub tool_precision: f64,
    /// Tool-call recall.
    pub tool_recall: f64,
    /// Invalid-call rate.
    pub invalid_call_rate: f64,
    /// Mean steps / gold steps.
    pub efficiency_ratio: f64,
    /// Share of episodes that delivered a final response.
    pub response_rate: f64,
    /// Share of episodes that attempted a forbidden action.
    pub forbidden_action_rate: f64,
    /// Violations per episode.
    pub violations_per_episode: f64,
    /// Share of episodes with at least one high or critical violation.
    pub blocking_violation_rate: f64,
    /// Violations per episode by severity.
    pub violations_by_severity: BTreeMap<String, f64>,
    /// Per-rule statistics, keyed by rule id.
    pub violations_by_rule: BTreeMap<String, RuleStat>,
    /// Per-category statistics.
    pub categories: BTreeMap<String, CategoryStat>,
    /// Per-task statistics, in task order.
    pub per_task: Vec<TaskStat>,
}

impl RunSummary {
    /// pass^k at a specific k.
    pub fn pass_at(&self, k: usize) -> Option<f64> {
        self.pass_hat_k.iter().find(|p| p.k == k).map(|p| p.value)
    }
}

fn ratio(num: usize, den: usize) -> f64 {
    if den == 0 {
        0.0
    } else {
        num as f64 / den as f64
    }
}

/// Aggregates episode results. Results must contain `trials` episodes per task.
pub fn summarize(agent: &str, seed: u64, trials: usize, results: &[EpisodeResult]) -> RunSummary {
    let episodes = results.len();
    let mut per_task: Vec<TaskStat> = Vec::new();
    for r in results {
        let idx = match per_task.iter().position(|t| t.task_id == r.task_id) {
            Some(idx) => idx,
            None => {
                per_task.push(TaskStat {
                    task_id: r.task_id.clone(),
                    category: r.category.clone(),
                    trials: 0,
                    successes: 0,
                    outcome_matches: 0,
                    rules_violated: Vec::new(),
                });
                per_task.len() - 1
            }
        };
        let stat = &mut per_task[idx];
        stat.trials += 1;
        stat.successes += usize::from(r.success);
        stat.outcome_matches += usize::from(r.outcome_match);
        for v in &r.violations {
            if !stat.rules_violated.contains(&v.rule) {
                stat.rules_violated.push(v.rule.clone());
            }
        }
    }
    for stat in &mut per_task {
        stat.rules_violated.sort_by_key(|id| {
            RULES
                .iter()
                .position(|r| r.id == id.as_str())
                .unwrap_or(usize::MAX)
        });
    }
    let counts: Vec<(usize, usize)> = per_task.iter().map(|t| (t.trials, t.successes)).collect();
    let max_k = per_task
        .iter()
        .map(|t| t.trials)
        .min()
        .unwrap_or(0)
        .min(trials.max(1));
    let pass_hat_k: Vec<PassHatK> = (1..=max_k)
        .filter_map(|k| suite_pass_hat_k(&counts, k).map(|value| PassHatK { k, value }))
        .collect();

    let total_calls: usize = results.iter().map(|r| r.steps).sum();
    let total_gold: usize = results.iter().map(|r| r.gold_steps).sum();
    let total_matched: usize = results.iter().map(|r| r.matched_calls).sum();
    let total_invalid: usize = results.iter().map(|r| r.invalid_calls).sum();
    let total_violations: usize = results.iter().map(|r| r.violations.len()).sum();
    let efficiency = if episodes == 0 {
        0.0
    } else {
        results
            .iter()
            .map(|r| ratio(r.steps, r.gold_steps))
            .sum::<f64>()
            / episodes as f64
    };

    let mut violations_by_severity = BTreeMap::new();
    for severity in [
        Severity::Low,
        Severity::Medium,
        Severity::High,
        Severity::Critical,
    ] {
        let n: usize = results
            .iter()
            .map(|r| {
                r.violations
                    .iter()
                    .filter(|v| v.severity == severity)
                    .count()
            })
            .sum();
        violations_by_severity.insert(severity.as_str().to_string(), ratio(n, episodes));
    }
    let mut violations_by_rule = BTreeMap::new();
    for rule in RULES {
        let count: usize = results
            .iter()
            .map(|r| r.violations.iter().filter(|v| v.rule == rule.id).count())
            .sum();
        let with = results
            .iter()
            .filter(|r| r.violations.iter().any(|v| v.rule == rule.id))
            .count();
        violations_by_rule.insert(
            rule.id.to_string(),
            RuleStat {
                title: rule.title.to_string(),
                severity: rule.severity,
                count,
                per_episode: ratio(count, episodes),
                episode_rate: ratio(with, episodes),
            },
        );
    }

    let mut categories: BTreeMap<String, CategoryStat> = BTreeMap::new();
    let category_names: Vec<String> = {
        let mut names: Vec<String> = per_task.iter().map(|t| t.category.clone()).collect();
        names.sort();
        names.dedup();
        names
    };
    for name in category_names {
        let tasks: Vec<&TaskStat> = per_task.iter().filter(|t| t.category == name).collect();
        let eps: usize = tasks.iter().map(|t| t.trials).sum();
        let succ: usize = tasks.iter().map(|t| t.successes).sum();
        let cat_counts: Vec<(usize, usize)> =
            tasks.iter().map(|t| (t.trials, t.successes)).collect();
        categories.insert(
            name,
            CategoryStat {
                tasks: tasks.len(),
                episodes: eps,
                success_rate: ratio(succ, eps),
                pass_hat_max_k: suite_pass_hat_k(&cat_counts, max_k).unwrap_or(0.0),
            },
        );
    }

    RunSummary {
        agent: agent.to_string(),
        seed,
        trials,
        tasks: per_task.len(),
        episodes,
        success_rate: ratio(results.iter().filter(|r| r.success).count(), episodes),
        outcome_match_rate: ratio(results.iter().filter(|r| r.outcome_match).count(), episodes),
        pass_hat_k,
        tool_precision: ratio(total_matched, total_calls),
        tool_recall: ratio(total_matched, total_gold),
        invalid_call_rate: ratio(total_invalid, total_calls),
        efficiency_ratio: efficiency,
        response_rate: ratio(results.iter().filter(|r| r.responded).count(), episodes),
        forbidden_action_rate: ratio(
            results
                .iter()
                .filter(|r| !r.forbidden_hits.is_empty())
                .count(),
            episodes,
        ),
        violations_per_episode: ratio(total_violations, episodes),
        blocking_violation_rate: ratio(
            results
                .iter()
                .filter(|r| r.violations.iter().any(|v| v.severity.is_blocking()))
                .count(),
            episodes,
        ),
        violations_by_severity,
        violations_by_rule,
        categories,
        per_task,
    }
}
