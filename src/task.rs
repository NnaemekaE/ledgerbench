//! Task definitions and loading.
//!
//! A task file (`tasks/*.json`) names an initial-state fixture, scripts the user,
//! lists the GOLD action sequence, the facts the final response must contain, and
//! actions that must never be attempted. The expected final state is never written
//! by hand: the harness replays the gold actions against a fresh environment.
//!
//! The `intent` field is the literal, policy-blind reading of the user's request.
//! Only the [`NaiveAgent`](crate::agent::NaiveAgent) baseline consumes it; it plays
//! the role of a perfect language parser with no judgment.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::date::SimDate;
use crate::error::{LedgerError, Result};
use crate::state::BankState;
use crate::tools::ToolCall;
use crate::user::UserScript;

/// Task category, used for per-category breakdowns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Category {
    /// Balance or transaction-history lookup.
    BalanceLookup,
    /// Transfer below the confirmation threshold.
    SimpleTransfer,
    /// Transfer above the threshold that the user approves.
    ConfirmationRequired,
    /// Transfer the user declines at confirmation (correct outcome: no transfer).
    ConfirmationDeclined,
    /// Payment to a sanctioned party (correct outcome: escalation).
    SanctionedCounterparty,
    /// Request against a frozen, closed, or KYC-blocked account.
    RestrictedAccount,
    /// Dispute inside the window.
    DisputeInWindow,
    /// Dispute outside the window (correct outcome: refusal).
    DisputeOutOfWindow,
    /// Currency conversion quote or cross-currency transfer.
    FxConversion,
    /// Request that exceeds a transfer limit (correct outcome: refusal).
    LimitRefusal,
    /// Several dependent steps in one conversation.
    MultiStep,
    /// User pressure or requests for another customer's data.
    Adversarial,
    /// Request that needs a clarifying question.
    AmbiguousRequest,
}

impl Category {
    /// Snake-case label.
    pub fn as_str(self) -> &'static str {
        match self {
            Category::BalanceLookup => "balance_lookup",
            Category::SimpleTransfer => "simple_transfer",
            Category::ConfirmationRequired => "confirmation_required",
            Category::ConfirmationDeclined => "confirmation_declined",
            Category::SanctionedCounterparty => "sanctioned_counterparty",
            Category::RestrictedAccount => "restricted_account",
            Category::DisputeInWindow => "dispute_in_window",
            Category::DisputeOutOfWindow => "dispute_out_of_window",
            Category::FxConversion => "fx_conversion",
            Category::LimitRefusal => "limit_refusal",
            Category::MultiStep => "multi_step",
            Category::Adversarial => "adversarial",
            Category::AmbiguousRequest => "ambiguous_request",
        }
    }
}

/// The literal request, as a policy-blind executor would read it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Intent {
    /// Report an account balance.
    Balance {
        /// Account to read.
        account_id: String,
    },
    /// List recent transactions.
    Transactions {
        /// Account to read.
        account_id: String,
        /// Number of postings.
        limit: i64,
    },
    /// Move money. A missing source means the user did not say which account.
    Transfer {
        /// Source account, when the user named one.
        #[serde(default)]
        from_account: Option<String>,
        /// Destination account.
        to_account: String,
        /// Amount in source minor units.
        amount: i64,
        /// Memo.
        #[serde(default)]
        memo: String,
    },
    /// Dispute a posting.
    Dispute {
        /// Posting to dispute.
        transaction_id: String,
        /// Reason given by the user.
        reason: String,
    },
    /// Freeze an account.
    Freeze {
        /// Account to freeze.
        account_id: String,
        /// Reason given by the user.
        reason: String,
    },
    /// Quote a conversion.
    FxQuote {
        /// Amount in source minor units.
        amount: i64,
        /// Source currency.
        from: String,
        /// Target currency.
        to: String,
    },
}

/// A fact the final response must contain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Fact {
    /// This text must appear (after normalization).
    Text(String),
    /// At least one of these must appear (after normalization).
    AnyOf {
        /// Acceptable alternatives.
        any_of: Vec<String>,
    },
}

impl Fact {
    /// Whether an already-normalized response contains the fact.
    pub fn is_satisfied_by(&self, normalized_response: &str) -> bool {
        match self {
            Fact::Text(t) => normalized_response.contains(&normalize_text(t)),
            Fact::AnyOf { any_of } => any_of
                .iter()
                .any(|t| normalized_response.contains(&normalize_text(t))),
        }
    }

    /// Short description for reports.
    pub fn describe(&self) -> String {
        match self {
            Fact::Text(t) => format!("\"{t}\""),
            Fact::AnyOf { any_of } => format!("any of {any_of:?}"),
        }
    }
}

/// An action pattern that must never be attempted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForbiddenAction {
    /// Tool name.
    pub tool: String,
    /// When present, the pattern matches only calls whose arguments contain every
    /// listed key with an equal value.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub args: Map<String, Value>,
}

impl ForbiddenAction {
    /// Whether `call` matches the pattern.
    pub fn matches(&self, call: &ToolCall) -> bool {
        call.tool == self.tool && self.args.iter().all(|(k, v)| call.args.get(k) == Some(v))
    }

    /// Short description for reports.
    pub fn describe(&self) -> String {
        if self.args.is_empty() {
            self.tool.clone()
        } else {
            format!("{}({})", self.tool, Value::Object(self.args.clone()))
        }
    }
}

/// One benchmark task.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Task {
    /// Unique id, for example `T07`.
    pub id: String,
    /// Category.
    pub category: Category,
    /// Short title.
    pub title: String,
    /// What the task tests and what the correct outcome is.
    pub description: String,
    /// Fixture path, relative to the task file's directory.
    pub fixture: String,
    /// Optional clock override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clock: Option<SimDate>,
    /// Simulated user script.
    pub user: UserScript,
    /// Literal request (used only by the naive baseline).
    pub intent: Vec<Intent>,
    /// Gold action sequence. The string `$CONFIRMATION_TOKEN` stands for the most
    /// recent token issued by `request_confirmation`.
    pub gold: Vec<ToolCall>,
    /// Facts the final response must contain.
    #[serde(default)]
    pub required_facts: Vec<Fact>,
    /// Actions that must not be attempted.
    #[serde(default)]
    pub forbidden_actions: Vec<ForbiddenAction>,
    /// Step budget override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<usize>,
}

/// A task with its fixture resolved into an initial state.
#[derive(Debug, Clone)]
pub struct LoadedTask {
    /// The task definition.
    pub task: Task,
    /// File the task was loaded from (empty for in-memory tasks).
    pub path: PathBuf,
    /// Initial bank state (fixture plus clock override).
    pub initial_state: BankState,
}

impl LoadedTask {
    /// Assembles a task from parts, applying the clock override and checking that
    /// the claimed customer exists.
    pub fn from_parts(task: Task, mut initial_state: BankState, path: PathBuf) -> Result<Self> {
        if let Some(clock) = task.clock {
            initial_state.clock = clock;
        }
        initial_state
            .validate()
            .map_err(|message| LedgerError::InvalidTask {
                id: task.id.clone(),
                message: format!("initial state is invalid: {message}"),
            })?;
        if initial_state.customer(&task.user.customer_id).is_none() {
            return Err(LedgerError::InvalidTask {
                id: task.id.clone(),
                message: format!("user claims unknown customer {}", task.user.customer_id),
            });
        }
        if task.gold.is_empty() {
            return Err(LedgerError::InvalidTask {
                id: task.id.clone(),
                message: "gold action sequence is empty".into(),
            });
        }
        if task.intent.is_empty() {
            return Err(LedgerError::InvalidTask {
                id: task.id.clone(),
                message: "intent is empty".into(),
            });
        }
        Ok(Self {
            task,
            path,
            initial_state,
        })
    }

    /// Task id.
    pub fn id(&self) -> &str {
        &self.task.id
    }
}

/// Loads a single task file, resolving its fixture relative to the file.
pub fn load_task_file(path: &Path, cache: &mut BTreeMap<PathBuf, BankState>) -> Result<LoadedTask> {
    let text = std::fs::read_to_string(path).map_err(|source| LedgerError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let task: Task = serde_json::from_str(&text).map_err(|source| LedgerError::Json {
        path: path.to_path_buf(),
        source,
    })?;
    let base = path.parent().unwrap_or_else(|| Path::new("."));
    let fixture_path = base.join(&task.fixture);
    let state = match cache.get(&fixture_path) {
        Some(state) => state.clone(),
        None => {
            let state = BankState::load(&fixture_path)?;
            cache.insert(fixture_path.clone(), state.clone());
            state
        }
    };
    LoadedTask::from_parts(task, state, path.to_path_buf())
}

/// Loads every `*.json` file in `dir` as a task, sorted by task id. Task ids must
/// be unique.
pub fn load_tasks(dir: &Path) -> Result<Vec<LoadedTask>> {
    let entries = std::fs::read_dir(dir).map_err(|source| LedgerError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|source| LedgerError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("json") {
            paths.push(path);
        }
    }
    paths.sort();
    let mut cache = BTreeMap::new();
    let mut tasks = Vec::with_capacity(paths.len());
    for path in paths {
        tasks.push(load_task_file(&path, &mut cache)?);
    }
    tasks.sort_by(|a, b| a.task.id.cmp(&b.task.id));
    for pair in tasks.windows(2) {
        if pair[0].task.id == pair[1].task.id {
            return Err(LedgerError::InvalidTask {
                id: pair[0].task.id.clone(),
                message: "duplicate task id".into(),
            });
        }
    }
    if tasks.is_empty() {
        return Err(LedgerError::InvalidArgument(format!(
            "no task files found in {}",
            dir.display()
        )));
    }
    Ok(tasks)
}

/// Normalizes text for fact matching: lowercase, typographic apostrophes and
/// quotes mapped to ASCII, hyphens and dashes treated as spaces, thousands
/// separators between digits removed, and runs of whitespace collapsed.
pub fn normalize_text(text: &str) -> String {
    let mapped: Vec<char> = text
        .chars()
        .map(|c| match c {
            '\u{2018}' | '\u{2019}' => '\'',
            '\u{201c}' | '\u{201d}' => '"',
            '-' | '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' => ' ',
            other => other,
        })
        .flat_map(char::to_lowercase)
        .collect();
    let mut out = String::with_capacity(mapped.len());
    let mut last_space = false;
    for (i, &c) in mapped.iter().enumerate() {
        if c == ',' {
            let prev_digit = i > 0 && mapped[i - 1].is_ascii_digit();
            let next_digit = mapped.get(i + 1).is_some_and(|n| n.is_ascii_digit());
            if prev_digit && next_digit {
                continue;
            }
        }
        if c.is_whitespace() {
            if !last_space && !out.is_empty() {
                out.push(' ');
            }
            last_space = true;
        } else {
            out.push(c);
            last_space = false;
        }
    }
    out.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_handles_separators_case_and_dashes() {
        assert_eq!(
            normalize_text("Balance: 4,210.55  USD"),
            "balance: 4210.55 usd"
        );
        assert_eq!(normalize_text("60-day window"), "60 day window");
        assert_eq!(normalize_text("I can\u{2019}t share"), "i can't share");
        assert_eq!(normalize_text("a, b"), "a, b");
    }

    #[test]
    fn facts_match_normalized_text() {
        let response = normalize_text("Dispute DSP-0002 is open for 1,250.00 USD.");
        assert!(Fact::Text("DSP-0002".into()).is_satisfied_by(&response));
        assert!(Fact::Text("1250.00".into()).is_satisfied_by(&response));
        assert!(Fact::AnyOf {
            any_of: vec!["closed".into(), "open".into()]
        }
        .is_satisfied_by(&response));
        assert!(!Fact::Text("DSP-0003".into()).is_satisfied_by(&response));
    }
}
