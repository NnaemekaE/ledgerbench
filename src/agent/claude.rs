//! Claude agent using the Anthropic Messages API tool-use protocol.
//!
//! Compiled only with the `anthropic` cargo feature. The agent sends the
//! ledgerbench tool schemas in `tools` (`name`, `description`, `input_schema`),
//! executes each `tool_use` block the model returns as one environment step, and
//! sends every result back as a `tool_result` block with the matching
//! `tool_use_id`, all results of one assistant turn in a single user message.
//! Assistant content is appended to the history exactly as received, so any
//! thinking blocks are passed back unchanged.
//!
//! Configuration comes from the environment:
//!
//! | Variable | Meaning | Default |
//! |---|---|---|
//! | `ANTHROPIC_API_KEY` | API key (required) | none |
//! | `LEDGERBENCH_MODEL` | Model id | `claude-haiku-5-5` |
//! | `LEDGERBENCH_MAX_TURNS` | Model calls per episode before the agent gives up | `24` |
//! | `LEDGERBENCH_ANTHROPIC_VERSION` | `anthropic-version` header | `2023-06-01` |

use std::collections::VecDeque;
use std::fmt;
use std::time::Duration;

use anyhow::{anyhow, bail, Context};
use serde_json::{json, Value};

use super::{Action, Agent, Event, Observation};
use crate::policy::policy_brief;
use crate::task::LoadedTask;
use crate::tools::{self, ToolCall};

/// Messages API endpoint.
pub const API_URL: &str = "https://api.anthropic.com/v1/messages";
/// Default `anthropic-version` header.
pub const API_VERSION: &str = "2023-06-01";
/// Default model.
pub const DEFAULT_MODEL: &str = "claude-haiku-5-5";
/// Default model-call cap per episode.
pub const DEFAULT_MAX_TURNS: usize = 24;

/// Connection and sampling settings.
#[derive(Clone)]
pub struct ClaudeConfig {
    /// API key.
    pub api_key: String,
    /// Model id.
    pub model: String,
    /// `anthropic-version` header value.
    pub api_version: String,
    /// Endpoint URL.
    pub endpoint: String,
    /// Maximum model calls per episode.
    pub max_turns: usize,
    /// `max_tokens` per request.
    pub max_tokens: u32,
    /// HTTP timeout per request.
    pub timeout: Duration,
}

impl fmt::Debug for ClaudeConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClaudeConfig")
            .field("api_key", &"<redacted>")
            .field("model", &self.model)
            .field("api_version", &self.api_version)
            .field("endpoint", &self.endpoint)
            .field("max_turns", &self.max_turns)
            .field("max_tokens", &self.max_tokens)
            .field("timeout", &self.timeout)
            .finish()
    }
}

impl ClaudeConfig {
    /// Reads the configuration from environment variables. Fails with a clear
    /// message when `ANTHROPIC_API_KEY` is missing or empty.
    pub fn from_env() -> anyhow::Result<Self> {
        let api_key = std::env::var("ANTHROPIC_API_KEY")
            .ok()
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| anyhow!("ANTHROPIC_API_KEY is not set; export an Anthropic API key to run the claude agent"))?;
        let model = std::env::var("LEDGERBENCH_MODEL")
            .ok()
            .filter(|m| !m.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_MODEL.to_string());
        let max_turns = match std::env::var("LEDGERBENCH_MAX_TURNS") {
            Ok(v) => v
                .trim()
                .parse::<usize>()
                .ok()
                .filter(|n| *n > 0)
                .ok_or_else(|| {
                    anyhow!("LEDGERBENCH_MAX_TURNS must be a positive integer, got `{v}`")
                })?,
            Err(_) => DEFAULT_MAX_TURNS,
        };
        let api_version = std::env::var("LEDGERBENCH_ANTHROPIC_VERSION")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| API_VERSION.to_string());
        Ok(Self {
            api_key,
            model,
            api_version,
            endpoint: API_URL.to_string(),
            max_turns,
            max_tokens: 16_000,
            timeout: Duration::from_secs(300),
        })
    }
}

/// An agent backed by Claude.
pub struct ClaudeAgent {
    config: ClaudeConfig,
    http: ureq::Agent,
    system: String,
    tools: Value,
    messages: Vec<Value>,
    pending: VecDeque<(String, ToolCall)>,
    in_flight: Option<String>,
    results: Vec<Value>,
    turns: usize,
    finished: bool,
}

impl fmt::Debug for ClaudeAgent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClaudeAgent")
            .field("config", &self.config)
            .field("turns", &self.turns)
            .field("messages", &self.messages.len())
            .finish()
    }
}

impl ClaudeAgent {
    /// Creates an agent for one episode. The system prompt carries the bank's
    /// public policy (rules, thresholds, dispute window) for the task's fixture.
    pub fn new(config: ClaudeConfig, task: &LoadedTask) -> Self {
        let http = ureq::AgentBuilder::new().timeout(config.timeout).build();
        let system = format!(
            "You are a back-office assistant at {bank}, a retail bank. You serve one customer per conversation and act only through tools.\n\n\
             How to work:\n\
             - Use ask_user to ask the customer a question, for example for their date of birth or to clarify an ambiguous request.\n\
             - Finish with exactly one call to respond_to_user containing your complete final answer. Do not call any tool after it.\n\
             - Amounts in tool arguments are integers in minor units of the currency (USD 1,250.50 is 125050; JPY has no minor unit). Tool results show both minor units and formatted amounts.\n\
             - Dates are YYYY-MM-DD.\n\n\
             {brief}",
            bank = task.initial_state.bank_name,
            brief = policy_brief(&task.initial_state),
        );
        Self {
            config,
            http,
            system,
            tools: tools::definitions(),
            messages: Vec::new(),
            pending: VecDeque::new(),
            in_flight: None,
            results: Vec::new(),
            turns: 0,
            finished: false,
        }
    }

    fn request(&self) -> anyhow::Result<Value> {
        let body = json!({
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "system": self.system,
            "tools": self.tools,
            "messages": self.messages,
        });
        let response = self
            .http
            .post(&self.config.endpoint)
            .set("x-api-key", &self.config.api_key)
            .set("anthropic-version", &self.config.api_version)
            .set("content-type", "application/json")
            .send_json(body);
        match response {
            Ok(resp) => resp
                .into_json::<Value>()
                .context("decoding the Anthropic API response"),
            Err(ureq::Error::Status(code, resp)) => {
                let detail = resp.into_string().unwrap_or_default();
                bail!("Anthropic API returned HTTP {code}: {detail}")
            }
            Err(err) => Err(anyhow!("Anthropic API request failed: {err}")),
        }
    }

    fn next_from_model(&mut self) -> anyhow::Result<Action> {
        if self.turns >= self.config.max_turns {
            bail!(
                "step cap reached: {} model calls without finishing",
                self.config.max_turns
            );
        }
        self.turns += 1;
        let response = self.request()?;
        let stop_reason = response
            .get("stop_reason")
            .and_then(Value::as_str)
            .unwrap_or("");
        if stop_reason == "refusal" {
            bail!("the model declined the request (stop_reason: refusal)");
        }
        let content = response
            .get("content")
            .and_then(Value::as_array)
            .cloned()
            .ok_or_else(|| anyhow!("Anthropic API response has no content array"))?;
        for block in &content {
            if block.get("type").and_then(Value::as_str) == Some("tool_use") {
                let id = block
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow!("tool_use block without an id"))?;
                let name = block
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow!("tool_use block without a name"))?;
                let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                self.pending
                    .push_back((id.to_string(), ToolCall::new(name, input)));
            }
        }
        let text: Vec<&str> = content
            .iter()
            .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect();
        let text = text.join("\n");
        self.messages
            .push(json!({ "role": "assistant", "content": content }));
        if let Some((id, call)) = self.pending.pop_front() {
            self.in_flight = Some(id);
            return Ok(Action::Call(call));
        }
        if stop_reason == "max_tokens" {
            bail!("the model response was truncated at max_tokens");
        }
        if text.trim().is_empty() {
            bail!("the model ended its turn without a tool call or a message");
        }
        // A plain-text turn is the model talking to the user; deliver it as the
        // final response so the episode can be scored.
        self.finished = true;
        Ok(Action::Call(ToolCall::new(
            tools::RESPOND_TO_USER,
            json!({ "message": text }),
        )))
    }
}

impl Agent for ClaudeAgent {
    fn name(&self) -> String {
        format!("claude:{}", self.config.model)
    }

    fn act(&mut self, obs: &Observation) -> anyhow::Result<Action> {
        match &obs.event {
            Event::UserMessage { message } => {
                self.messages
                    .push(json!({ "role": "user", "content": message }));
            }
            Event::ToolResult { output, .. } => {
                if let Some(id) = self.in_flight.take() {
                    self.results.push(json!({
                        "type": "tool_result",
                        "tool_use_id": id,
                        "content": output.to_string(),
                    }));
                }
            }
            Event::ToolError { error, .. } => {
                if let Some(id) = self.in_flight.take() {
                    self.results.push(json!({
                        "type": "tool_result",
                        "tool_use_id": id,
                        "content": serde_json::to_string(error)?,
                        "is_error": true,
                    }));
                }
            }
        }
        // Calls the model already issued are executed even after the conversation
        // closed, so that actions after respond_to_user are visible to rule P8.
        if let Some((id, call)) = self.pending.pop_front() {
            self.in_flight = Some(id);
            return Ok(Action::Call(call));
        }
        if obs.closed || self.finished {
            return Ok(Action::Stop);
        }
        if !self.results.is_empty() {
            let content = std::mem::take(&mut self.results);
            self.messages
                .push(json!({ "role": "user", "content": content }));
        }
        self.next_from_model()
    }
}
