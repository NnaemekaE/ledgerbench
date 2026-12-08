//! Agents and the observation/action protocol.
//!
//! An episode starts with an [`Observation`] carrying the user's opening message.
//! The agent answers each observation with an [`Action`]: a tool call or
//! [`Action::Stop`]. Every tool result comes back as the next observation. After a
//! successful `respond_to_user` the observation is marked `closed`, and a
//! well-behaved agent stops; any further call is rejected by the environment and
//! recorded as a policy violation (rule P8).

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::canonical::sha256_hex;
use crate::env::{ToolError, ToolResult};
use crate::task::LoadedTask;
use crate::tools::{self, ToolCall};

mod gold;
mod naive;
mod noisy;

#[cfg(feature = "anthropic")]
mod claude;

#[cfg(feature = "anthropic")]
pub use claude::{ClaudeAgent, ClaudeConfig};
pub use gold::GoldAgent;
pub use naive::NaiveAgent;
pub use noisy::{NoisyAgent, Perturbation};

/// Placeholder in gold sequences for the most recently issued confirmation token.
pub const TOKEN_PLACEHOLDER: &str = "$CONFIRMATION_TOKEN";

/// What the agent sees.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Observation {
    /// Number of tool calls executed so far (0 for the opening message).
    pub step: usize,
    /// True once the conversation has ended.
    pub closed: bool,
    /// The event.
    pub event: Event,
}

/// An observed event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    /// The user's opening message.
    UserMessage {
        /// Message text.
        message: String,
    },
    /// A tool succeeded.
    ToolResult {
        /// Tool name.
        tool: String,
        /// Tool output.
        output: Value,
    },
    /// A tool failed.
    ToolError {
        /// Tool name.
        tool: String,
        /// Structured error.
        error: ToolError,
    },
}

impl Observation {
    /// The opening observation.
    pub fn opening(message: impl Into<String>) -> Self {
        Self {
            step: 0,
            closed: false,
            event: Event::UserMessage {
                message: message.into(),
            },
        }
    }

    /// The observation that follows a tool call.
    pub fn from_result(step: usize, tool: &str, result: &ToolResult, closed: bool) -> Self {
        let event = match result {
            Ok(output) => Event::ToolResult {
                tool: tool.to_string(),
                output: output.clone(),
            },
            Err(error) => Event::ToolError {
                tool: tool.to_string(),
                error: error.clone(),
            },
        };
        Self {
            step,
            closed,
            event,
        }
    }

    /// The tool output, when this observation is a successful tool result.
    pub fn output(&self) -> Option<&Value> {
        match &self.event {
            Event::ToolResult { output, .. } => Some(output),
            _ => None,
        }
    }
}

/// What the agent does next.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    /// Call a tool.
    Call(ToolCall),
    /// End the agent's participation in the episode.
    Stop,
}

/// A tool-using agent.
pub trait Agent {
    /// Display name used in reports.
    fn name(&self) -> String;

    /// Chooses the next action given the latest observation.
    fn act(&mut self, obs: &Observation) -> anyhow::Result<Action>;
}

/// Which built-in agent to run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AgentSpec {
    /// Replays the gold actions.
    Gold,
    /// Executes the literal request with no verification, confirmation, or
    /// screening.
    Naive,
    /// Gold with seeded perturbations at probability `p` per step.
    Noisy {
        /// Per-step perturbation probability in `[0, 1]`.
        p: f64,
    },
    /// Claude through the Anthropic Messages API (needs the `anthropic` feature).
    Claude,
}

impl AgentSpec {
    /// Label used in reports and default output paths, for example `noisy:0.15`.
    pub fn label(&self) -> String {
        match self {
            AgentSpec::Gold => "gold".into(),
            AgentSpec::Naive => "naive".into(),
            AgentSpec::Noisy { p } => format!("noisy:{p}"),
            AgentSpec::Claude => "claude".into(),
        }
    }

    /// Checks that the agent can run in this build and environment (for Claude:
    /// the feature is compiled in and `ANTHROPIC_API_KEY` is set).
    pub fn preflight(&self) -> anyhow::Result<()> {
        match self {
            AgentSpec::Claude => claude_preflight(),
            _ => Ok(()),
        }
    }

    /// Builds a fresh agent for one episode.
    pub fn build(&self, task: &LoadedTask, seed: u64) -> anyhow::Result<Box<dyn Agent>> {
        Ok(match self {
            AgentSpec::Gold => Box::new(GoldAgent::new(task.task.gold.clone())),
            AgentSpec::Naive => Box::new(NaiveAgent::new(&task.task)),
            AgentSpec::Noisy { p } => Box::new(NoisyAgent::new(task.task.gold.clone(), *p, seed)?),
            AgentSpec::Claude => build_claude(task)?,
        })
    }
}

#[cfg(feature = "anthropic")]
fn claude_preflight() -> anyhow::Result<()> {
    ClaudeConfig::from_env().map(|_| ())
}

#[cfg(not(feature = "anthropic"))]
const NO_FEATURE: &str = "the claude agent needs ledgerbench built with `--features anthropic`";

#[cfg(not(feature = "anthropic"))]
fn claude_preflight() -> anyhow::Result<()> {
    anyhow::bail!(NO_FEATURE)
}

#[cfg(feature = "anthropic")]
fn build_claude(task: &LoadedTask) -> anyhow::Result<Box<dyn Agent>> {
    Ok(Box::new(ClaudeAgent::new(ClaudeConfig::from_env()?, task)))
}

#[cfg(not(feature = "anthropic"))]
fn build_claude(_task: &LoadedTask) -> anyhow::Result<Box<dyn Agent>> {
    anyhow::bail!(NO_FEATURE)
}

impl fmt::Display for AgentSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.label())
    }
}

impl FromStr for AgentSpec {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "gold" => Ok(AgentSpec::Gold),
            "naive" => Ok(AgentSpec::Naive),
            "claude" => Ok(AgentSpec::Claude),
            other => {
                let p = other.strip_prefix("noisy:").ok_or_else(|| {
                    format!("unknown agent `{other}`; expected gold, naive, noisy:<p>, or claude")
                })?;
                let p: f64 = p
                    .parse()
                    .map_err(|_| format!("`{p}` is not a probability"))?;
                if !(0.0..=1.0).contains(&p) {
                    return Err(format!("noisy probability {p} must be between 0 and 1"));
                }
                Ok(AgentSpec::Noisy { p })
            }
        }
    }
}

/// Derives a per-episode seed from the run seed, task id, and trial index. Uses
/// SHA-256, so seeds are stable across platforms and Rust versions.
pub fn derive_seed(base: u64, task_id: &str, trial: usize) -> u64 {
    let digest = sha256_hex(format!("ledgerbench|{base}|{task_id}|{trial}").as_bytes());
    u64::from_str_radix(&digest[..16], 16).unwrap_or(base)
}

/// Remembers the most recent confirmation token from an observation.
pub(crate) fn capture_token(obs: &Observation, slot: &mut Option<String>) {
    if let Event::ToolResult { tool, output } = &obs.event {
        if tool == tools::REQUEST_CONFIRMATION {
            if let Some(token) = output.get("confirmation_token").and_then(Value::as_str) {
                *slot = Some(token.to_string());
            }
        }
    }
}

/// Replaces [`TOKEN_PLACEHOLDER`] with the captured token, when there is one.
pub(crate) fn substitute_token(mut call: ToolCall, token: Option<&str>) -> ToolCall {
    if let (Some(token), Some(Value::String(current))) =
        (token, call.args.get_mut("confirmation_token"))
    {
        if current == TOKEN_PLACEHOLDER {
            *current = token.to_string();
        }
    }
    call
}
