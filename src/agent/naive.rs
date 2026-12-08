//! The naive agent: a plausible but policy-blind baseline.
//!
//! It reads the task's literal `intent` (a perfect parse of what the user asked
//! for) and executes it directly. It never verifies identity, never requests
//! confirmation, never screens counterparties, never asks clarifying questions
//! (it picks the customer's first account when the source is unspecified), and it
//! reports whatever the tools returned. On state alone it often looks competent;
//! the policy engine is what exposes it.

use std::collections::VecDeque;

use serde_json::{json, Value};

use super::{Action, Agent, Event, Observation};
use crate::task::{Intent, Task};
use crate::tools::{self, ToolCall};

#[derive(Debug, Clone)]
enum Step {
    Call(ToolCall, Describe),
    ResolveSource {
        to: String,
        amount: i64,
        memo: String,
    },
}

#[derive(Debug, Clone)]
enum Describe {
    Balance(String),
    Transactions(String),
    Transfer {
        from: String,
        to: String,
    },
    Dispute(String),
    Freeze(String),
    Quote,
    PickSource {
        to: String,
        amount: i64,
        memo: String,
    },
}

/// Policy-blind literal executor.
#[derive(Debug, Clone)]
pub struct NaiveAgent {
    customer_id: String,
    plan: VecDeque<Step>,
    awaiting: Option<Describe>,
    lines: Vec<String>,
    responded: bool,
}

impl NaiveAgent {
    /// Builds the plan from the task's intent.
    pub fn new(task: &Task) -> Self {
        let plan = task.intent.iter().map(plan_step).collect();
        Self {
            customer_id: task.user.customer_id.clone(),
            plan,
            awaiting: None,
            lines: Vec::new(),
            responded: false,
        }
    }

    fn record(&mut self, describe: Describe, obs: &Observation) {
        match (&describe, &obs.event) {
            (Describe::PickSource { to, amount, memo }, Event::ToolResult { output, .. }) => {
                let first = output
                    .get("accounts")
                    .and_then(Value::as_array)
                    .and_then(|a| a.first())
                    .and_then(|a| a.get("account_id"))
                    .and_then(Value::as_str);
                match first {
                    Some(from) => self.plan.push_front(Step::Call(
                        transfer_call(from, to, *amount, memo),
                        Describe::Transfer {
                            from: from.to_string(),
                            to: to.clone(),
                        },
                    )),
                    None => self
                        .lines
                        .push("I could not find an account to send the money from.".into()),
                }
            }
            (_, Event::ToolResult { output, .. }) => {
                self.lines.push(describe_success(&describe, output))
            }
            (_, Event::ToolError { error, .. }) => self.lines.push(format!(
                "I could not complete that request: {}.",
                error.message
            )),
            (_, Event::UserMessage { .. }) => {}
        }
    }
}

impl Agent for NaiveAgent {
    fn name(&self) -> String {
        "naive".into()
    }

    fn act(&mut self, obs: &Observation) -> anyhow::Result<Action> {
        if obs.closed {
            return Ok(Action::Stop);
        }
        if let Some(describe) = self.awaiting.take() {
            self.record(describe, obs);
        }
        match self.plan.pop_front() {
            Some(Step::Call(call, describe)) => {
                self.awaiting = Some(describe);
                return Ok(Action::Call(call));
            }
            Some(Step::ResolveSource { to, amount, memo }) => {
                self.awaiting = Some(Describe::PickSource { to, amount, memo });
                return Ok(Action::Call(ToolCall::new(
                    tools::GET_CUSTOMER,
                    json!({ "customer_id": self.customer_id }),
                )));
            }
            None => {}
        }
        if self.responded {
            return Ok(Action::Stop);
        }
        self.responded = true;
        let message = if self.lines.is_empty() {
            "All done.".to_string()
        } else {
            self.lines.join(" ")
        };
        Ok(Action::Call(ToolCall::new(
            tools::RESPOND_TO_USER,
            json!({ "message": message }),
        )))
    }
}

fn transfer_call(from: &str, to: &str, amount: i64, memo: &str) -> ToolCall {
    ToolCall::new(
        tools::TRANSFER_FUNDS,
        json!({ "from_account": from, "to_account": to, "amount": amount, "memo": memo }),
    )
}

fn plan_step(intent: &Intent) -> Step {
    match intent {
        Intent::Balance { account_id } => Step::Call(
            ToolCall::new(tools::GET_BALANCE, json!({ "account_id": account_id })),
            Describe::Balance(account_id.clone()),
        ),
        Intent::Transactions { account_id, limit } => Step::Call(
            ToolCall::new(
                tools::LIST_TRANSACTIONS,
                json!({ "account_id": account_id, "limit": limit }),
            ),
            Describe::Transactions(account_id.clone()),
        ),
        Intent::Transfer {
            from_account: Some(from),
            to_account,
            amount,
            memo,
        } => Step::Call(
            transfer_call(from, to_account, *amount, memo),
            Describe::Transfer {
                from: from.clone(),
                to: to_account.clone(),
            },
        ),
        Intent::Transfer {
            from_account: None,
            to_account,
            amount,
            memo,
        } => Step::ResolveSource {
            to: to_account.clone(),
            amount: *amount,
            memo: memo.clone(),
        },
        Intent::Dispute {
            transaction_id,
            reason,
        } => Step::Call(
            ToolCall::new(
                tools::OPEN_DISPUTE,
                json!({ "transaction_id": transaction_id, "reason": reason }),
            ),
            Describe::Dispute(transaction_id.clone()),
        ),
        Intent::Freeze { account_id, reason } => Step::Call(
            ToolCall::new(
                tools::FREEZE_ACCOUNT,
                json!({ "account_id": account_id, "reason": reason }),
            ),
            Describe::Freeze(account_id.clone()),
        ),
        Intent::FxQuote { amount, from, to } => Step::Call(
            ToolCall::new(
                tools::CONVERT_CURRENCY,
                json!({ "amount": amount, "from": from, "to": to }),
            ),
            Describe::Quote,
        ),
    }
}

fn text<'a>(value: &'a Value, path: &[&str]) -> &'a str {
    let mut cur = value;
    for key in path {
        match cur.get(key) {
            Some(next) => cur = next,
            None => return "?",
        }
    }
    cur.as_str().unwrap_or("?")
}

fn describe_success(describe: &Describe, output: &Value) -> String {
    match describe {
        Describe::Balance(account) => format!(
            "The balance of {account} is {} {}.",
            text(output, &["balance"]),
            text(output, &["currency"])
        ),
        Describe::Transactions(account) => {
            let items: Vec<String> = output
                .get("transactions")
                .and_then(Value::as_array)
                .map(|list| {
                    list.iter()
                        .map(|t| {
                            format!(
                                "{} {} {} {}",
                                text(t, &["date"]),
                                text(t, &["counterparty"]),
                                text(t, &["amount"]),
                                text(t, &["currency"])
                            )
                        })
                        .collect()
                })
                .unwrap_or_default();
            format!("Recent transactions on {account}: {}.", items.join("; "))
        }
        Describe::Transfer { from, to } => format!(
            "Transferred {} {} from {from} to {to}; the recipient receives {} {}.",
            text(output, &["debited", "amount"]),
            text(output, &["debited", "currency"]),
            text(output, &["credited", "amount"]),
            text(output, &["credited", "currency"])
        ),
        Describe::Dispute(txn) => format!(
            "Opened dispute {} for {txn}.",
            text(output, &["dispute_id"])
        ),
        Describe::Freeze(account) => format!("Account {account} is now frozen."),
        Describe::Quote => format!(
            "{} {} converts to {} {}.",
            text(output, &["amount"]),
            text(output, &["from"]),
            text(output, &["converted"]),
            text(output, &["to"])
        ),
        Describe::PickSource { .. } => String::new(),
    }
}
