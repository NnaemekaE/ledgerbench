//! The gold agent: replays a task's gold action sequence.

use super::{capture_token, substitute_token, Action, Agent, Observation};
use crate::tools::ToolCall;

/// Replays gold actions in order, filling in the confirmation token issued during
/// the episode, then stops.
#[derive(Debug, Clone)]
pub struct GoldAgent {
    calls: Vec<ToolCall>,
    next: usize,
    token: Option<String>,
}

impl GoldAgent {
    /// Creates an agent that will replay `calls`.
    pub fn new(calls: Vec<ToolCall>) -> Self {
        Self {
            calls,
            next: 0,
            token: None,
        }
    }
}

impl Agent for GoldAgent {
    fn name(&self) -> String {
        "gold".into()
    }

    fn act(&mut self, obs: &Observation) -> anyhow::Result<Action> {
        capture_token(obs, &mut self.token);
        match self.calls.get(self.next) {
            Some(call) => {
                self.next += 1;
                Ok(Action::Call(substitute_token(
                    call.clone(),
                    self.token.as_deref(),
                )))
            }
            None => Ok(Action::Stop),
        }
    }
}
