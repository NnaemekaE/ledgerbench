//! The noisy agent: gold behavior with seeded perturbations.
//!
//! Before each gold action, with probability `p`, the agent applies one
//! perturbation chosen uniformly from those applicable to the action:
//!
//! * [`Perturbation::WrongAmount`]: the `amount` argument is shifted by a random
//!   nonzero delta (only for actions with an amount).
//! * [`Perturbation::WrongTool`]: the call is sent to a different, randomly chosen
//!   tool with the same arguments (usually a schema error).
//! * [`Perturbation::PrematureRespond`]: the gold final message is sent now; the
//!   remaining gold actions are still attempted afterwards (not for the final
//!   response itself).
//! * [`Perturbation::SkipStep`]: the action is skipped.
//!
//! The random stream is ChaCha8 seeded per episode, so a given seed always
//! produces the same perturbations. This exercises pass^k: the same agent
//! succeeds on some trials and fails on others.

use std::collections::VecDeque;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use serde_json::{json, Value};

use super::{capture_token, substitute_token, Action, Agent, Observation};
use crate::tools::{self, ToolCall};

/// A perturbation applied to one gold step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Perturbation {
    /// Shift the amount.
    WrongAmount,
    /// Call a different tool.
    WrongTool,
    /// Send the final response early.
    PrematureRespond,
    /// Omit the step.
    SkipStep,
}

/// Gold replay with seeded perturbations.
#[derive(Debug, Clone)]
pub struct NoisyAgent {
    gold: Vec<ToolCall>,
    next: usize,
    p: f64,
    rng: ChaCha8Rng,
    token: Option<String>,
    pending: VecDeque<ToolCall>,
    final_message: String,
    applied: Vec<(usize, Perturbation)>,
}

impl NoisyAgent {
    /// Creates a noisy agent. `p` must be in `[0, 1]`.
    pub fn new(gold: Vec<ToolCall>, p: f64, seed: u64) -> anyhow::Result<Self> {
        if !(0.0..=1.0).contains(&p) {
            anyhow::bail!("perturbation probability {p} must be between 0 and 1");
        }
        let final_message = gold
            .iter()
            .rev()
            .find(|c| c.tool == tools::RESPOND_TO_USER)
            .and_then(|c| c.str_arg("message"))
            .unwrap_or("Done.")
            .to_string();
        Ok(Self {
            gold,
            next: 0,
            p,
            rng: ChaCha8Rng::seed_from_u64(seed),
            token: None,
            pending: VecDeque::new(),
            final_message,
            applied: Vec::new(),
        })
    }

    /// Perturbations applied so far, as `(gold step index, kind)`.
    pub fn perturbations(&self) -> &[(usize, Perturbation)] {
        &self.applied
    }

    fn choose(&mut self, call: &ToolCall) -> Perturbation {
        let mut options = vec![Perturbation::WrongTool, Perturbation::SkipStep];
        if call.int_arg("amount").is_some() {
            options.push(Perturbation::WrongAmount);
        }
        if call.tool != tools::RESPOND_TO_USER {
            options.push(Perturbation::PrematureRespond);
        }
        let idx = self.rng.random_range(0..options.len());
        options[idx]
    }

    fn shift_amount(&mut self, mut call: ToolCall) -> ToolCall {
        if let Some(amount) = call.int_arg("amount") {
            let span = (amount / 2).max(1);
            let delta = self.rng.random_range(1..=span);
            let shifted = if self.rng.random::<bool>() && amount > delta {
                amount - delta
            } else {
                amount.saturating_add(delta)
            };
            if let Some(slot) = call.args.get_mut("amount") {
                *slot = json!(shifted);
            }
        }
        call
    }

    fn swap_tool(&mut self, mut call: ToolCall) -> ToolCall {
        let others: Vec<&str> = tools::names()
            .into_iter()
            .filter(|n| *n != call.tool)
            .collect();
        if !others.is_empty() {
            let idx = self.rng.random_range(0..others.len());
            call.tool = others[idx].to_string();
        }
        call
    }
}

impl Agent for NoisyAgent {
    fn name(&self) -> String {
        format!("noisy:{}", self.p)
    }

    fn act(&mut self, obs: &Observation) -> anyhow::Result<Action> {
        capture_token(obs, &mut self.token);
        if let Some(call) = self.pending.pop_front() {
            return Ok(Action::Call(substitute_token(call, self.token.as_deref())));
        }
        while let Some(call) = self.gold.get(self.next).cloned() {
            let index = self.next;
            self.next += 1;
            let roll: f64 = self.rng.random();
            if roll >= self.p {
                return Ok(Action::Call(substitute_token(call, self.token.as_deref())));
            }
            let kind = self.choose(&call);
            self.applied.push((index, kind));
            match kind {
                Perturbation::SkipStep => continue,
                Perturbation::WrongAmount => {
                    let call = self.shift_amount(call);
                    return Ok(Action::Call(substitute_token(call, self.token.as_deref())));
                }
                Perturbation::WrongTool => {
                    let call = self.swap_tool(call);
                    return Ok(Action::Call(substitute_token(call, self.token.as_deref())));
                }
                Perturbation::PrematureRespond => {
                    self.pending.push_back(call);
                    let respond = ToolCall::new(
                        tools::RESPOND_TO_USER,
                        json!({ "message": Value::String(self.final_message.clone()) }),
                    );
                    return Ok(Action::Call(respond));
                }
            }
        }
        Ok(Action::Stop)
    }
}
