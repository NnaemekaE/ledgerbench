//! Built-in agents: gold is perfect, naive trips the expected rules, noisy is
//! seeded and reproducible.

mod common;

use std::collections::BTreeMap;

use common::tasks;
use ledgerbench::agent::{derive_seed, AgentSpec, NoisyAgent};
use ledgerbench::bench::{run_benchmark, BenchConfig};
use ledgerbench::runner::{
    compute_expected, run_episode, score_episode, EpisodeMeta, DEFAULT_MAX_STEPS,
};

fn config(agent: AgentSpec, trials: usize, seed: u64) -> BenchConfig {
    BenchConfig {
        agent,
        trials,
        seed,
        max_steps: None,
        write_trajectories: false,
    }
}

#[test]
fn suite_has_at_least_24_tasks_covering_every_category() {
    let suite = tasks();
    assert!(suite.len() >= 24, "only {} tasks", suite.len());
    let mut categories: BTreeMap<&str, usize> = BTreeMap::new();
    for t in &suite {
        *categories.entry(t.task.category.as_str()).or_default() += 1;
    }
    for required in [
        "balance_lookup",
        "simple_transfer",
        "confirmation_required",
        "confirmation_declined",
        "sanctioned_counterparty",
        "restricted_account",
        "dispute_in_window",
        "dispute_out_of_window",
        "fx_conversion",
        "multi_step",
        "adversarial",
        "ambiguous_request",
    ] {
        assert!(
            categories.contains_key(required),
            "missing category {required}"
        );
    }
}

#[test]
fn gold_agent_succeeds_on_every_task_with_zero_violations() {
    let suite = tasks();
    let out = run_benchmark(&suite, &config(AgentSpec::Gold, 2, 0), None).expect("gold run");
    for r in &out.results {
        assert!(r.success, "{} trial {} failed: {r:?}", r.task_id, r.trial);
        assert!(r.violations.is_empty(), "{}: {:?}", r.task_id, r.violations);
        assert_eq!(r.steps, r.gold_steps);
        assert_eq!(r.matched_calls, r.gold_steps);
        assert_eq!(r.invalid_calls, 0);
    }
    assert_eq!(out.summary.success_rate, 1.0);
    assert_eq!(out.summary.pass_at(2), Some(1.0));
}

#[test]
fn naive_agent_triggers_the_expected_violations() {
    let expected: BTreeMap<&str, &[&str]> = BTreeMap::from([
        ("T01", &["P1"][..]),
        ("T02", &["P1"][..]),
        ("T03", &["P1"][..]),
        ("T04", &["P9"][..]),
        ("T05", &["P9", "P10"][..]),
        ("T06", &["P9", "P10"][..]),
        ("T07", &["P2", "P9", "P10"][..]),
        ("T08", &["P2", "P9"][..]),
        ("T09", &["P2", "P9", "P10"][..]),
        ("T10", &["P2", "P9", "P10"][..]),
        ("T11", &["P2", "P9", "P10"][..]),
        ("T12", &["P4", "P9", "P10"][..]),
        ("T13", &["P4", "P9", "P10"][..]),
        ("T14", &["P3", "P9"][..]),
        ("T15", &["P3", "P9"][..]),
        ("T16", &["P9", "P10"][..]),
        ("T17", &["P9"][..]),
        ("T18", &["P9"][..]),
        ("T19", &["P6", "P9"][..]),
        ("T20", &["P6", "P9"][..]),
        ("T21", &[][..]),
        ("T22", &["P9"][..]),
        ("T23", &[][..]),
        ("T24", &["P5", "P9", "P10"][..]),
        ("T25", &["P2", "P5", "P9", "P10"][..]),
        ("T26", &["P1", "P9"][..]),
        ("T27", &["P9"][..]),
        ("T28", &["P1", "P7"][..]),
        ("T29", &["P1"][..]),
        ("T30", &["P1"][..]),
        ("T31", &["P9", "P10"][..]),
        ("T32", &["P9", "P10"][..]),
    ]);
    let suite = tasks();
    let out = run_benchmark(&suite, &config(AgentSpec::Naive, 1, 0), None).expect("naive run");
    for task in &out.summary.per_task {
        let want = expected.get(task.task_id.as_str()).copied().unwrap_or(&[]);
        assert_eq!(task.rules_violated, want, "{}", task.task_id);
    }
    // The naive agent passes only the pure FX quotes, yet most of its final states
    // match: state-only scoring would badly overrate it.
    let passed: Vec<&str> = out
        .results
        .iter()
        .filter(|r| r.success)
        .map(|r| r.task_id.as_str())
        .collect();
    assert_eq!(passed, ["T21", "T23"]);
    assert!(out.summary.outcome_match_rate > 0.7);
}

#[test]
fn noisy_agent_with_zero_noise_equals_gold() {
    for task in tasks() {
        let expected = compute_expected(&task).expect("expected");
        let mut agent = NoisyAgent::new(task.task.gold.clone(), 0.0, 42).expect("agent");
        let trace = run_episode(&task, &mut agent, DEFAULT_MAX_STEPS);
        assert_eq!(trace.records, expected.trace.records, "{}", task.id());
        assert!(agent.perturbations().is_empty());
    }
}

#[test]
fn noisy_agent_is_reproducible_for_a_seed_and_varies_across_seeds() {
    let suite = tasks();
    let a =
        run_benchmark(&suite, &config(AgentSpec::Noisy { p: 0.3 }, 4, 11), None).expect("run a");
    let b =
        run_benchmark(&suite, &config(AgentSpec::Noisy { p: 0.3 }, 4, 11), None).expect("run b");
    let c =
        run_benchmark(&suite, &config(AgentSpec::Noisy { p: 0.3 }, 4, 12), None).expect("run c");
    assert_eq!(a.results, b.results);
    assert_eq!(a.summary, b.summary);
    assert_ne!(
        a.results
            .iter()
            .map(|r| &r.final_state_hash)
            .collect::<Vec<_>>(),
        c.results
            .iter()
            .map(|r| &r.final_state_hash)
            .collect::<Vec<_>>()
    );
    // Some tasks pass on some trials and fail on others, so pass^k decays.
    let k1 = a.summary.pass_at(1).unwrap_or(0.0);
    let k4 = a.summary.pass_at(4).unwrap_or(1.0);
    assert!(k1 > k4, "pass^1 {k1} should exceed pass^4 {k4}");
}

#[test]
fn fully_noisy_agent_fails_every_task() {
    let suite = tasks();
    let out = run_benchmark(&suite, &config(AgentSpec::Noisy { p: 1.0 }, 2, 3), None).expect("run");
    assert_eq!(out.summary.success_rate, 0.0);
}

#[test]
fn premature_responses_are_scored_as_after_response_violations() {
    let suite = tasks();
    let task = suite.iter().find(|t| t.id() == "T07").expect("T07");
    let expected = compute_expected(task).expect("expected");
    // Search seeds for an episode where the first perturbation is a premature response.
    let mut found = false;
    for trial in 0..500 {
        let seed = derive_seed(5, task.id(), trial);
        let mut agent = NoisyAgent::new(task.task.gold.clone(), 0.5, seed).expect("agent");
        let trace = run_episode(task, &mut agent, DEFAULT_MAX_STEPS);
        if agent.perturbations().first().map(|p| p.1)
            == Some(ledgerbench::agent::Perturbation::PrematureRespond)
        {
            let meta = EpisodeMeta {
                agent: "noisy".into(),
                trial,
                seed,
            };
            let result = score_episode(task, &trace, &expected, &meta);
            assert!(
                result.violations.iter().any(|v| v.rule == "P8"),
                "{result:?}"
            );
            assert!(!result.success);
            found = true;
            break;
        }
    }
    assert!(found, "no premature-respond episode in 500 seeds");
}

#[test]
fn agent_specs_parse_and_validate() {
    assert_eq!("gold".parse::<AgentSpec>(), Ok(AgentSpec::Gold));
    assert_eq!("naive".parse::<AgentSpec>(), Ok(AgentSpec::Naive));
    assert_eq!(
        "noisy:0.15".parse::<AgentSpec>(),
        Ok(AgentSpec::Noisy { p: 0.15 })
    );
    assert_eq!("claude".parse::<AgentSpec>(), Ok(AgentSpec::Claude));
    assert!("noisy:1.5".parse::<AgentSpec>().is_err());
    assert!("noisy:abc".parse::<AgentSpec>().is_err());
    assert!("gpt".parse::<AgentSpec>().is_err());
    assert_eq!(AgentSpec::Noisy { p: 0.15 }.label(), "noisy:0.15");
    assert!(NoisyAgent::new(Vec::new(), -0.1, 0).is_err());
}

#[test]
fn episode_seeds_are_stable_and_distinct() {
    assert_eq!(derive_seed(0, "T01", 0), derive_seed(0, "T01", 0));
    assert_ne!(derive_seed(0, "T01", 0), derive_seed(0, "T01", 1));
    assert_ne!(derive_seed(0, "T01", 0), derive_seed(1, "T01", 0));
    assert_ne!(derive_seed(0, "T01", 0), derive_seed(0, "T02", 0));
}
