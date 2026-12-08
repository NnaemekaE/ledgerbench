//! End-to-end tests of the built `ledgerbench` binary.

mod common;

use std::path::Path;
use std::process::{Command, Output};

use common::{root, temp_dir};
use serde_json::Value;

fn bin() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_ledgerbench"));
    cmd.current_dir(root());
    cmd.env_remove("ANTHROPIC_API_KEY");
    cmd
}

fn run(args: &[&str]) -> Output {
    bin().args(args).output().expect("binary runs")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn path_str(p: &Path) -> &str {
    p.to_str().expect("utf-8 path")
}

#[test]
fn tools_prints_the_llm_tool_schemas() {
    let out = run(&["tools"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let tools: Value = serde_json::from_str(&stdout(&out)).expect("valid JSON");
    let list = tools.as_array().expect("array");
    assert_eq!(list.len(), 13);
    for t in list {
        assert!(t["name"].is_string() && t["description"].is_string());
        assert_eq!(t["input_schema"]["type"], "object");
        assert_eq!(t["input_schema"]["additionalProperties"], false);
    }
    assert!(list.iter().any(|t| t["name"] == "respond_to_user"));
}

#[test]
fn validate_accepts_the_shipped_suite() {
    let out = run(&["validate", "tasks"]);
    assert!(out.status.success(), "{}{}", stdout(&out), stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("validated 32 tasks"), "{text}");
    assert_eq!(text.lines().filter(|l| l.starts_with("ok")).count(), 32);
}

#[test]
fn validate_rejects_a_task_whose_gold_violates_policy() {
    let dir = temp_dir("cli-bad-suite");
    let source =
        std::fs::read_to_string(root().join("tasks/t01_balance_checking.json")).expect("read task");
    let mut task: Value = serde_json::from_str(&source).expect("json");
    // Drop the verification step: the gold now reads a balance unverified (P1).
    task["gold"].as_array_mut().expect("gold").remove(0);
    task["fixture"] =
        Value::String(path_str(&root().join("fixtures/retail_core.json")).to_string());
    std::fs::write(
        dir.join("t01.json"),
        serde_json::to_string_pretty(&task).expect("ser"),
    )
    .expect("write");
    let out = run(&["validate", path_str(&dir)]);
    assert_eq!(out.status.code(), Some(1), "{}", stdout(&out));
    assert!(
        stdout(&out).contains("gold violates P1"),
        "{}",
        stdout(&out)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn run_replay_and_report_work_end_to_end() {
    let dir = temp_dir("cli-e2e");
    let gold = dir.join("gold");
    let naive = dir.join("naive");
    let out = run(&[
        "run",
        "--agent",
        "gold",
        "--tasks",
        "tasks",
        "--trials",
        "2",
        "--seed",
        "3",
        "--out",
        path_str(&gold),
    ]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains("| gold | 32 x 2 | 100.0% | 100.0% |"),
        "{}",
        stdout(&out)
    );
    for file in ["summary.json", "episodes.jsonl", "report.md"] {
        assert!(gold.join(file).is_file(), "missing {file}");
    }
    let episodes = std::fs::read_to_string(gold.join("episodes.jsonl")).expect("episodes");
    assert_eq!(episodes.lines().count(), 64);

    let trajectory = gold.join("trajectories/T09/trial-1.jsonl");
    let out = run(&["replay", path_str(&trajectory)]);
    assert!(out.status.success(), "{}", stdout(&out));
    assert!(stdout(&out).contains("OK: observations and state hashes identical at every step"));

    let out = run(&[
        "run",
        "--agent",
        "naive",
        "--trials",
        "2",
        "--out",
        path_str(&naive),
        "--no-trajectories",
    ]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(!naive.join("trajectories").exists());

    let combined = dir.join("combined");
    let out = run(&[
        "report",
        path_str(&gold),
        path_str(&naive),
        "--output",
        path_str(&combined),
    ]);
    assert!(out.status.success(), "{}", stderr(&out));
    let md = std::fs::read_to_string(combined.join("report.md")).expect("report.md");
    assert!(
        md.contains("| Rule | Severity | Title | gold | naive |"),
        "{md}"
    );
    let json: Value = serde_json::from_str(
        &std::fs::read_to_string(combined.join("report.json")).expect("report.json"),
    )
    .expect("json");
    assert_eq!(json["runs"].as_array().map(Vec::len), Some(2));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn replay_fails_on_a_tampered_trajectory() {
    let dir = temp_dir("cli-tamper");
    let out = run(&[
        "run",
        "--agent",
        "gold",
        "--trials",
        "1",
        "--out",
        path_str(&dir),
    ]);
    assert!(out.status.success(), "{}", stderr(&out));
    let path = dir.join("trajectories/T04/trial-0.jsonl");
    let text = std::fs::read_to_string(&path).expect("read");
    let tampered: String = text
        .lines()
        .map(|line| {
            if line.contains("\"record\":\"step\"") && line.contains("transfer_funds") {
                line.replacen("\"amount\":25000", "\"amount\":25001", 1)
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    assert_ne!(tampered, text);
    std::fs::write(&path, tampered).expect("write");
    let out = run(&["replay", path_str(&path)]);
    assert_eq!(out.status.code(), Some(1), "{}", stdout(&out));
    assert!(stdout(&out).contains("MISMATCH"), "{}", stdout(&out));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bad_arguments_fail_cleanly() {
    let unknown_agent = run(&["run", "--agent", "oracle"]);
    assert!(!unknown_agent.status.success());
    assert!(
        stderr(&unknown_agent).contains("unknown agent"),
        "{}",
        stderr(&unknown_agent)
    );

    let bad_p = run(&["run", "--agent", "noisy:2"]);
    assert!(!bad_p.status.success());

    let missing = run(&["validate", "no-such-dir"]);
    assert_eq!(missing.status.code(), Some(2));
    assert!(stderr(&missing).starts_with("error:"));

    let zero = run(&[
        "run",
        "--agent",
        "gold",
        "--trials",
        "0",
        "--out",
        path_str(&temp_dir("cli-zero")),
    ]);
    assert_eq!(zero.status.code(), Some(2));
}

#[test]
fn claude_agent_reports_a_clear_error_without_network_access() {
    let dir = temp_dir("cli-claude");
    let out = run(&[
        "run",
        "--agent",
        "claude",
        "--trials",
        "1",
        "--out",
        path_str(&dir),
    ]);
    assert_eq!(out.status.code(), Some(2));
    let err = stderr(&out);
    assert!(
        err.contains("ANTHROPIC_API_KEY is not set") || err.contains("--features anthropic"),
        "{err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn version_and_help_are_available() {
    let out = run(&["--version"]);
    assert!(out.status.success());
    assert!(stdout(&out).contains("ledgerbench 0.1.0"));
    let help = run(&["--help"]);
    for cmd in ["run", "replay", "tools", "validate", "report"] {
        assert!(stdout(&help).contains(cmd), "help lacks {cmd}");
    }
}
