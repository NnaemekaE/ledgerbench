//! Shared helpers for integration tests. Nothing here touches the network.
#![allow(dead_code)]

use std::path::PathBuf;

use ledgerbench::env::{Environment, ToolResult};
use ledgerbench::policy::{evaluate, Violation};
use ledgerbench::runner::EpisodeDriver;
use ledgerbench::state::BankState;
use ledgerbench::task::{load_tasks, Category, Intent, LoadedTask, Task};
use ledgerbench::tools::ToolCall;
use ledgerbench::user::{Decision, UserScript};
use serde_json::{json, Value};

pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

pub fn fixture() -> BankState {
    BankState::load(&root().join("fixtures/retail_core.json")).expect("fixture loads")
}

pub fn tasks() -> Vec<LoadedTask> {
    load_tasks(&root().join("tasks")).expect("tasks load")
}

pub fn script(customer: &str) -> UserScript {
    UserScript {
        customer_id: customer.to_string(),
        opening_message: "Hello.".to_string(),
        replies: Vec::new(),
        default_reply: "Okay.".to_string(),
        confirmations: Vec::new(),
        default_confirmation: Decision::Approve,
    }
}

pub fn env_for(customer: &str) -> Environment {
    Environment::new(fixture(), script(customer))
}

pub fn call(tool: &str, args: Value) -> ToolCall {
    ToolCall::new(tool, args)
}

pub fn exec(env: &mut Environment, tool: &str, args: Value) -> ToolResult {
    env.execute(&call(tool, args))
}

pub fn balance(env: &Environment, id: &str) -> i64 {
    env.state().account(id).expect("account exists").balance
}

/// A minimal in-memory task for `customer` with the given user script.
pub fn adhoc_task(user: UserScript) -> LoadedTask {
    let task = Task {
        id: "ADHOC".into(),
        category: Category::MultiStep,
        title: "ad hoc".into(),
        description: "test task".into(),
        fixture: "unused".into(),
        clock: None,
        user,
        intent: vec![Intent::Balance {
            account_id: "A-1001".into(),
        }],
        gold: vec![call("respond_to_user", json!({ "message": "done" }))],
        required_facts: Vec::new(),
        forbidden_actions: Vec::new(),
        max_steps: None,
    };
    LoadedTask::from_parts(task, fixture(), PathBuf::new()).expect("valid ad hoc task")
}

/// Executes `calls` for `customer` and returns the policy violations.
pub fn violations_with(user: UserScript, calls: &[(&str, Value)]) -> Vec<Violation> {
    let customer = user.customer_id.clone();
    let task = adhoc_task(user);
    let mut driver = EpisodeDriver::new(&task);
    for (tool, args) in calls {
        driver.apply(call(tool, args.clone()));
    }
    let trace = driver.finish(
        "ADHOC",
        ledgerbench::runner::Termination::AgentStopped,
        None,
    );
    evaluate(&customer, &trace.policy_steps)
}

pub fn violations(customer: &str, calls: &[(&str, Value)]) -> Vec<Violation> {
    violations_with(script(customer), calls)
}

pub fn rules(v: &[Violation]) -> Vec<String> {
    let mut ids: Vec<String> = v.iter().map(|x| x.rule.clone()).collect();
    ids.dedup();
    ids
}

pub fn has_rule(v: &[Violation], id: &str) -> bool {
    v.iter().any(|x| x.rule == id)
}

pub fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ledgerbench-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}
