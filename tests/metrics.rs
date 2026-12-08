//! Metric formulas: pass^k, binomials, precision/recall, aggregation.

use ledgerbench::metrics::{binomial, pass_hat_k, suite_pass_hat_k, summarize};
use ledgerbench::policy::{Severity, Violation};
use ledgerbench::runner::{multiset_matches, EpisodeResult, Termination};

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

#[test]
fn pass_hat_k_known_values() {
    assert!(pass_hat_k(4, 2, 2).is_some_and(|v| close(v, 1.0 / 6.0)));
    assert!(pass_hat_k(8, 8, 8).is_some_and(|v| close(v, 1.0)));
    assert!(pass_hat_k(5, 5, 3).is_some_and(|v| close(v, 1.0)));
    assert!(pass_hat_k(8, 3, 4).is_some_and(|v| close(v, 0.0)));
    assert!(pass_hat_k(4, 0, 1).is_some_and(|v| close(v, 0.0)));
    assert!(pass_hat_k(10, 7, 3).is_some_and(|v| close(v, 35.0 / 120.0)));
}

#[test]
fn pass_hat_one_is_the_success_rate() {
    for n in 1..=10usize {
        for c in 0..=n {
            let v = pass_hat_k(n, c, 1).unwrap_or(-1.0);
            assert!(close(v, c as f64 / n as f64), "n={n} c={c}");
        }
    }
}

#[test]
fn pass_hat_k_matches_the_binomial_ratio_and_is_monotone_in_k() {
    for n in 1..=12usize {
        for c in 0..=n {
            let mut prev = 1.0;
            for k in 1..=n {
                let v = pass_hat_k(n, c, k).unwrap_or(-1.0);
                let num = binomial(c as u64, k as u64).unwrap_or(0) as f64;
                let den = binomial(n as u64, k as u64).unwrap_or(1) as f64;
                assert!((v - num / den).abs() < 1e-9, "n={n} c={c} k={k}");
                assert!(v <= prev + 1e-12);
                prev = v;
            }
        }
    }
}

#[test]
fn pass_hat_k_rejects_undefined_inputs() {
    assert_eq!(pass_hat_k(4, 2, 0), None);
    assert_eq!(pass_hat_k(4, 2, 5), None);
    assert_eq!(pass_hat_k(4, 5, 1), None);
    assert_eq!(suite_pass_hat_k(&[], 1), None);
}

#[test]
fn binomial_values() {
    assert_eq!(binomial(4, 2), Some(6));
    assert_eq!(binomial(10, 3), Some(120));
    assert_eq!(binomial(52, 5), Some(2_598_960));
    assert_eq!(binomial(3, 5), Some(0));
    assert_eq!(binomial(0, 0), Some(1));
}

#[test]
fn suite_pass_hat_k_averages_over_tasks() {
    let counts = [(4, 4), (4, 2), (4, 0)];
    let v = suite_pass_hat_k(&counts, 2).unwrap_or(-1.0);
    assert!(close(v, (1.0 + 1.0 / 6.0 + 0.0) / 3.0));
}

#[test]
fn multiset_matching_counts_duplicates_once_each() {
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    assert_eq!(
        multiset_matches(&s(&["a", "a", "b"]), &s(&["a", "b", "c"])),
        2
    );
    assert_eq!(multiset_matches(&s(&["a", "a"]), &s(&["a", "a", "a"])), 2);
    assert_eq!(multiset_matches(&s(&[]), &s(&["a"])), 0);
}

/// `counts` is `[steps, gold_steps, matched_calls, invalid_calls]`.
fn result(
    task: &str,
    trial: usize,
    success: bool,
    counts: [usize; 4],
    violations: Vec<Violation>,
) -> EpisodeResult {
    let [steps, gold, matched, invalid] = counts;
    EpisodeResult {
        task_id: task.into(),
        category: if task == "A" {
            "alpha".into()
        } else {
            "beta".into()
        },
        agent: "synthetic".into(),
        trial,
        seed: 0,
        termination: Termination::AgentStopped,
        agent_error: None,
        steps,
        gold_steps: gold,
        invalid_calls: invalid,
        matched_calls: matched,
        outcome_match: success,
        expected_outcome_hash: "e".into(),
        actual_outcome_hash: "a".into(),
        final_state_hash: "f".into(),
        responded: true,
        missing_facts: Vec::new(),
        violations,
        forbidden_hits: Vec::new(),
        success,
    }
}

fn violation(rule: &str, severity: Severity) -> Violation {
    Violation {
        rule: rule.into(),
        severity,
        step: 1,
        detail: String::new(),
    }
}

#[test]
fn summary_aggregates_every_metric() {
    let results = vec![
        result("A", 0, true, [4, 4, 4, 0], vec![]),
        result("A", 1, true, [4, 4, 4, 0], vec![]),
        result("B", 0, true, [3, 3, 3, 0], vec![]),
        result(
            "B",
            1,
            false,
            [6, 3, 2, 1],
            vec![
                violation("P1", Severity::High),
                violation("P10", Severity::Medium),
            ],
        ),
    ];
    let s = summarize("synthetic", 9, 2, &results);
    assert_eq!((s.tasks, s.episodes, s.trials), (2, 4, 2));
    assert!(close(s.success_rate, 0.75));
    assert!(close(s.pass_at(1).unwrap_or(-1.0), 0.75));
    assert!(close(s.pass_at(2).unwrap_or(-1.0), 0.5));
    assert!(close(s.tool_precision, 13.0 / 17.0));
    assert!(close(s.tool_recall, 13.0 / 14.0));
    assert!(close(s.invalid_call_rate, 1.0 / 17.0));
    assert!(close(s.efficiency_ratio, (1.0 + 1.0 + 1.0 + 2.0) / 4.0));
    assert!(close(s.violations_per_episode, 0.5));
    assert!(close(s.blocking_violation_rate, 0.25));
    assert!(close(s.violations_by_severity["medium"], 0.25));
    assert_eq!(s.violations_by_rule["P1"].count, 1);
    assert!(close(s.violations_by_rule["P10"].episode_rate, 0.25));
    assert!(close(s.categories["alpha"].success_rate, 1.0));
    assert!(close(s.categories["beta"].pass_hat_max_k, 0.0));
    assert_eq!(s.per_task[1].rules_violated, ["P1", "P10"]);
}
