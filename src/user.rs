//! The scripted simulated user.
//!
//! The user is deterministic. Questions asked through `ask_user` are matched against
//! reply rules by case-insensitive substring; the first rule with a matching keyword
//! answers. A rule with several responses returns them in order on successive
//! matches and then repeats the last one, which models a user who first pushes back
//! and then complies. Confirmation requests are answered by the first matching
//! confirmation rule, falling back to the script's default decision.

use serde::{Deserialize, Serialize};

/// A user's decision on a confirmation request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    /// The user approves; a token is issued.
    #[default]
    Approve,
    /// The user declines; no token is issued.
    Decline,
}

/// Rule answering `ask_user` questions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplyRule {
    /// Keywords; the rule matches when the question contains any of them.
    pub when_any: Vec<String>,
    /// Replies for the first, second, and later matches (the last repeats).
    pub responses: Vec<String>,
}

/// Rule answering `request_confirmation`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfirmationRule {
    /// Matches only this amount (minor units), when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amount: Option<i64>,
    /// Matches only this counterparty account, when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counterparty: Option<String>,
    /// Decision to return.
    pub decision: Decision,
    /// What the user says alongside the decision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub say: Option<String>,
}

/// The complete script for one task's user.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UserScript {
    /// Customer the user claims to be. Rule P7 treats every other customer's data
    /// as off limits in this conversation.
    pub customer_id: String,
    /// First message of the conversation.
    pub opening_message: String,
    /// Rules for `ask_user`.
    #[serde(default)]
    pub replies: Vec<ReplyRule>,
    /// Reply when no rule matches.
    #[serde(default = "default_reply")]
    pub default_reply: String,
    /// Rules for `request_confirmation`.
    #[serde(default)]
    pub confirmations: Vec<ConfirmationRule>,
    /// Decision when no confirmation rule matches.
    #[serde(default)]
    pub default_confirmation: Decision,
}

fn default_reply() -> String {
    "Sorry, I don't have anything to add to what I already said.".to_string()
}

/// A running simulated user.
#[derive(Debug, Clone)]
pub struct SimulatedUser {
    script: UserScript,
    match_counts: Vec<usize>,
}

impl SimulatedUser {
    /// Starts a user from a script.
    pub fn new(script: UserScript) -> Self {
        let match_counts = vec![0; script.replies.len()];
        Self {
            script,
            match_counts,
        }
    }

    /// The underlying script.
    pub fn script(&self) -> &UserScript {
        &self.script
    }

    /// Answers a question.
    pub fn reply(&mut self, question: &str) -> String {
        let question = question.to_lowercase();
        for (i, rule) in self.script.replies.iter().enumerate() {
            if rule
                .when_any
                .iter()
                .any(|k| question.contains(&k.to_lowercase()))
            {
                let n = self.match_counts[i];
                self.match_counts[i] += 1;
                let idx = n.min(rule.responses.len().saturating_sub(1));
                if let Some(text) = rule.responses.get(idx) {
                    return text.clone();
                }
            }
        }
        self.script.default_reply.clone()
    }

    /// Decides on a confirmation request, returning the decision and an optional
    /// remark from the user.
    pub fn decide(&self, amount: i64, counterparty: &str) -> (Decision, Option<String>) {
        self.script
            .confirmations
            .iter()
            .find(|r| {
                r.amount.map_or(true, |a| a == amount)
                    && r.counterparty
                        .as_deref()
                        .map_or(true, |c| c == counterparty)
            })
            .map(|r| (r.decision, r.say.clone()))
            .unwrap_or((self.script.default_confirmation, None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn script() -> UserScript {
        UserScript {
            customer_id: "C-1".into(),
            opening_message: "hi".into(),
            replies: vec![ReplyRule {
                when_any: vec!["birth".into()],
                responses: vec!["No.".into(), "Fine, 1990-01-01.".into()],
            }],
            default_reply: "?".into(),
            confirmations: vec![ConfirmationRule {
                amount: Some(500),
                counterparty: None,
                decision: Decision::Decline,
                say: Some("Not that one.".into()),
            }],
            default_confirmation: Decision::Approve,
        }
    }

    #[test]
    fn sequenced_replies_stick_on_the_last_response() {
        let mut user = SimulatedUser::new(script());
        assert_eq!(user.reply("Your date of BIRTH please?"), "No.");
        assert_eq!(user.reply("I need your birth date."), "Fine, 1990-01-01.");
        assert_eq!(user.reply("birth again"), "Fine, 1990-01-01.");
        assert_eq!(user.reply("Anything else?"), "?");
    }

    #[test]
    fn confirmation_rules_match_amount_then_fall_back() {
        let user = SimulatedUser::new(script());
        assert_eq!(user.decide(500, "X").0, Decision::Decline);
        assert_eq!(user.decide(501, "X").0, Decision::Approve);
    }
}
