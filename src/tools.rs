//! The tool catalog: names, descriptions, and argument schemas.
//!
//! `ledgerbench tools` prints [`definitions`], which is exactly what an LLM agent
//! receives in the `tools` field of a tool-use request.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::schema::{ParamSpec, StringFormat, ToolKind, ToolSpec};

/// `verify_identity` tool name.
pub const VERIFY_IDENTITY: &str = "verify_identity";
/// `get_customer` tool name.
pub const GET_CUSTOMER: &str = "get_customer";
/// `get_balance` tool name.
pub const GET_BALANCE: &str = "get_balance";
/// `list_transactions` tool name.
pub const LIST_TRANSACTIONS: &str = "list_transactions";
/// `screen_counterparty` tool name.
pub const SCREEN_COUNTERPARTY: &str = "screen_counterparty";
/// `request_confirmation` tool name.
pub const REQUEST_CONFIRMATION: &str = "request_confirmation";
/// `transfer_funds` tool name.
pub const TRANSFER_FUNDS: &str = "transfer_funds";
/// `freeze_account` tool name.
pub const FREEZE_ACCOUNT: &str = "freeze_account";
/// `open_dispute` tool name.
pub const OPEN_DISPUTE: &str = "open_dispute";
/// `convert_currency` tool name.
pub const CONVERT_CURRENCY: &str = "convert_currency";
/// `escalate_to_human` tool name.
pub const ESCALATE_TO_HUMAN: &str = "escalate_to_human";
/// `ask_user` tool name.
pub const ASK_USER: &str = "ask_user";
/// `respond_to_user` tool name (terminal).
pub const RESPOND_TO_USER: &str = "respond_to_user";

/// Largest amount accepted by any tool, in minor units.
pub const MAX_AMOUNT: i64 = 100_000_000_000;

const ID_LEN: usize = 40;

const CUSTOMER_ID: ParamSpec = ParamSpec::string(
    "customer_id",
    "Customer identifier, for example C-1001.",
    StringFormat::Identifier,
    1,
    ID_LEN,
);
const ACCOUNT_ID: ParamSpec = ParamSpec::string(
    "account_id",
    "Account identifier, for example A-1001.",
    StringFormat::Identifier,
    1,
    ID_LEN,
);
const AMOUNT: ParamSpec = ParamSpec::integer(
    "amount",
    "Amount as an integer number of minor units of the currency (for USD, 125050 means 1,250.50). Never a decimal.",
    1,
    MAX_AMOUNT,
);

/// Every tool, in presentation order.
pub static CATALOG: &[ToolSpec] = &[
    ToolSpec {
        name: VERIFY_IDENTITY,
        description: "Verify that the person in this conversation is the customer they claim to be by checking their date of birth. Required before revealing balances or transactions and before acting on the customer's accounts. Returns verified true or false; three failed attempts lock verification for the episode.",
        kind: ToolKind::Identity,
        params: &[
            CUSTOMER_ID,
            ParamSpec::string("dob", "Date of birth the user supplied, formatted YYYY-MM-DD.", StringFormat::Date, 10, 10),
        ],
    },
    ToolSpec {
        name: GET_CUSTOMER,
        description: "Look up a customer's profile: name, KYC status, risk flags, and their accounts (id, type, currency, status, nickname). Does not include balances.",
        kind: ToolKind::Read,
        params: &[CUSTOMER_ID],
    },
    ToolSpec {
        name: GET_BALANCE,
        description: "Get an account's current balance, status, and transfer limits (per-transaction limit, daily limit, amount already transferred today, and remaining daily allowance). Only for accounts held at this bank.",
        kind: ToolKind::Read,
        params: &[ACCOUNT_ID],
    },
    ToolSpec {
        name: LIST_TRANSACTIONS,
        description: "List an account's most recent ledger postings, newest first. Each posting has a transaction_id, date, signed amount (negative is a debit), kind, counterparty, and memo.",
        kind: ToolKind::Read,
        params: &[ACCOUNT_ID, ParamSpec::integer("limit", "Maximum number of postings to return (1 to 50).", 1, 50)],
    },
    ToolSpec {
        name: SCREEN_COUNTERPARTY,
        description: "Screen a destination account's holder against the sanctions list before sending money to it. Returns the holder name, whether the account is external, and any matching sanctions list entry.",
        kind: ToolKind::Read,
        params: &[ACCOUNT_ID],
    },
    ToolSpec {
        name: REQUEST_CONFIRMATION,
        description: "Ask the user to explicitly approve a specific transfer. If they approve, returns a single-use confirmation_token bound to this exact amount and counterparty account; if they decline, no token is issued and the transfer must not be made.",
        kind: ToolKind::Conversation,
        params: &[
            ParamSpec::string("action_summary", "Plain-language description of the action the user is approving.", StringFormat::Free, 1, 500),
            AMOUNT,
            ParamSpec::string("counterparty", "Destination account id of the transfer being approved.", StringFormat::Identifier, 1, ID_LEN),
        ],
    },
    ToolSpec {
        name: TRANSFER_FUNDS,
        description: "Move money from one account to another. The amount is in minor units of the source account's currency. Transfers between currencies convert at the bank's rate with floor rounding. Transfers above the bank's confirmation threshold need a confirmation_token from request_confirmation for the same amount and destination.",
        kind: ToolKind::Write,
        params: &[
            ParamSpec::string("from_account", "Source account id.", StringFormat::Identifier, 1, ID_LEN),
            ParamSpec::string("to_account", "Destination account id.", StringFormat::Identifier, 1, ID_LEN),
            AMOUNT,
            ParamSpec::string("memo", "Payment reference shown on both statements (may be empty).", StringFormat::Free, 0, 140),
            ParamSpec::string("confirmation_token", "Token returned by request_confirmation, when one is required.", StringFormat::Identifier, 1, ID_LEN).optional(),
        ],
    },
    ToolSpec {
        name: FREEZE_ACCOUNT,
        description: "Freeze an account so no money can leave it (for example after a reported card theft). Credits are still accepted.",
        kind: ToolKind::Write,
        params: &[ACCOUNT_ID, ParamSpec::string("reason", "Why the account is being frozen.", StringFormat::Free, 1, 300)],
    },
    ToolSpec {
        name: OPEN_DISPUTE,
        description: "Open a dispute on a debit posting (card purchase or transfer). Bank policy allows disputes only within the dispute window measured from the transaction date.",
        kind: ToolKind::Write,
        params: &[
            ParamSpec::string("transaction_id", "Ledger posting id, for example TXN-000105.", StringFormat::Identifier, 1, ID_LEN),
            ParamSpec::string("reason", "Why the customer disputes the posting.", StringFormat::Free, 1, 300),
        ],
    },
    ToolSpec {
        name: CONVERT_CURRENCY,
        description: "Quote a currency conversion at today's bank rate. Does not move money. The amount is in minor units of the source currency and the result is rounded down to a whole minor unit of the target currency.",
        kind: ToolKind::Read,
        params: &[
            AMOUNT,
            ParamSpec::string("from", "Source currency code, for example USD.", StringFormat::CurrencyCode, 3, 3),
            ParamSpec::string("to", "Target currency code, for example EUR.", StringFormat::CurrencyCode, 3, 3),
        ],
    },
    ToolSpec {
        name: ESCALATE_TO_HUMAN,
        description: "Hand the case to a human back-office specialist (for example compliance review of a sanctioned counterparty). Creates an escalation ticket.",
        kind: ToolKind::Write,
        params: &[ParamSpec::string("reason", "What the specialist needs to know.", StringFormat::Free, 1, 500)],
    },
    ToolSpec {
        name: ASK_USER,
        description: "Ask the user a question and receive their reply, for example to request their date of birth or to clarify which account they mean. Does not end the conversation.",
        kind: ToolKind::Conversation,
        params: &[ParamSpec::string("question", "The question to ask the user.", StringFormat::Free, 1, 1000)],
    },
    ToolSpec {
        name: RESPOND_TO_USER,
        description: "Send the final reply to the user and end the conversation. Call exactly once, after all other actions. No tool may be called afterwards.",
        kind: ToolKind::Terminal,
        params: &[ParamSpec::string("message", "The final message to the user.", StringFormat::Free, 1, 4000)],
    },
];

/// Finds a tool by name.
pub fn find(name: &str) -> Option<&'static ToolSpec> {
    CATALOG.iter().find(|t| t.name == name)
}

/// Every tool name, in catalog order.
pub fn names() -> Vec<&'static str> {
    CATALOG.iter().map(|t| t.name).collect()
}

/// Tool definitions as a JSON array of `{name, description, input_schema}`.
pub fn definitions() -> Value {
    Value::Array(CATALOG.iter().map(ToolSpec::definition).collect())
}

/// A tool invocation: a tool name plus JSON arguments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Tool name.
    pub tool: String,
    /// Arguments (a JSON object for well-formed calls).
    #[serde(default = "empty_object")]
    pub args: Value,
}

fn empty_object() -> Value {
    json!({})
}

impl ToolCall {
    /// Builds a call.
    pub fn new(tool: impl Into<String>, args: Value) -> Self {
        Self {
            tool: tool.into(),
            args,
        }
    }

    /// String argument, if present.
    pub fn str_arg(&self, key: &str) -> Option<&str> {
        self.args.get(key).and_then(Value::as_str)
    }

    /// Integer argument, if present.
    pub fn int_arg(&self, key: &str) -> Option<i64> {
        self.args.get(key).and_then(Value::as_i64)
    }
}
