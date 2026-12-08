//! Trajectory recording and replay determinism.

mod common;

use common::{tasks, temp_dir};
use ledgerbench::agent::AgentSpec;
use ledgerbench::bench::{run_benchmark, trajectory_path, BenchConfig};
use ledgerbench::replay::replay;
use ledgerbench::trajectory::{from_jsonl, read, to_jsonl};

fn record(agent: AgentSpec, name: &str) -> std::path::PathBuf {
    let dir = temp_dir(name);
    let cfg = BenchConfig {
        agent,
        trials: 2,
        seed: 21,
        max_steps: None,
        write_trajectories: true,
    };
    run_benchmark(&tasks(), &cfg, Some(&dir)).expect("run");
    dir
}

#[test]
fn every_recorded_trajectory_replays_identically() {
    for (agent, name) in [
        (AgentSpec::Gold, "replay-gold"),
        (AgentSpec::Naive, "replay-naive"),
        (AgentSpec::Noisy { p: 0.3 }, "replay-noisy"),
    ] {
        let dir = record(agent, name);
        for task in tasks() {
            for trial in 0..2 {
                let path = trajectory_path(&dir, task.id(), trial);
                let trajectory = read(&path).expect("trajectory reads");
                let report = replay(&trajectory);
                assert!(
                    report.is_deterministic(),
                    "{}: {:?}",
                    path.display(),
                    report.mismatches
                );
                assert_eq!(report.steps_checked, trajectory.steps.len());
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn jsonl_round_trip_is_lossless() {
    let dir = record(AgentSpec::Noisy { p: 0.2 }, "replay-roundtrip");
    let path = trajectory_path(&dir, "T09", 1);
    let text = std::fs::read_to_string(&path).expect("read");
    let parsed = from_jsonl(&text).expect("parse");
    assert_eq!(to_jsonl(&parsed).expect("serialize"), text);
    assert!(text
        .lines()
        .next()
        .is_some_and(|l| l.contains("\"record\":\"header\"")));
    assert!(text
        .lines()
        .last()
        .is_some_and(|l| l.contains("\"record\":\"result\"")));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn runs_with_the_same_seed_write_byte_identical_trajectories() {
    let a = record(AgentSpec::Noisy { p: 0.25 }, "replay-bytes-a");
    let b = record(AgentSpec::Noisy { p: 0.25 }, "replay-bytes-b");
    for task in tasks() {
        let pa = trajectory_path(&a, task.id(), 1);
        let pb = trajectory_path(&b, task.id(), 1);
        assert_eq!(
            std::fs::read(&pa).expect("a"),
            std::fs::read(&pb).expect("b"),
            "{}",
            task.id()
        );
    }
    assert_eq!(
        std::fs::read(a.join("summary.json")).expect("a"),
        std::fs::read(b.join("summary.json")).expect("b")
    );
    let _ = std::fs::remove_dir_all(&a);
    let _ = std::fs::remove_dir_all(&b);
}

#[test]
fn replay_detects_tampered_hashes_and_actions() {
    let dir = record(AgentSpec::Gold, "replay-tamper");
    let path = trajectory_path(&dir, "T07", 0);
    let original = read(&path).expect("read");

    let mut hash_tampered = original.clone();
    hash_tampered.steps[3].state_hash = "0".repeat(64);
    let report = replay(&hash_tampered);
    assert!(
        report
            .mismatches
            .iter()
            .any(|m| m.step == 4 && m.field == "state_hash"),
        "{report:?}"
    );

    let mut action_tampered = original.clone();
    action_tampered.steps[3].action.args["amount"] = serde_json::json!(185_001);
    let report = replay(&action_tampered);
    assert!(
        report.mismatches.iter().any(|m| m.field == "observation"),
        "{report:?}"
    );
    assert!(
        report.mismatches.iter().any(|m| m.field == "violations"),
        "{report:?}"
    );

    let mut state_tampered = original;
    state_tampered.header.initial_state.accounts[0].balance += 1;
    let report = replay(&state_tampered);
    assert!(
        report
            .mismatches
            .iter()
            .any(|m| m.field == "initial_state_hash"),
        "{report:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
