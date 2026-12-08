//! The environment: executes tool calls against bank state.
//!
//! [`Environment::execute`] validates arguments against the tool's schema, then
//! applies the tool. Hard invariants are enforced here and surface as structured
//! [`ToolError`]s: insufficient funds, frozen or closed accounts, incomplete KYC,
//! sanctions hits, per-transaction and daily limits, invalid or mismatched
//! confirmation tokens, and any action after the conversation has ended. Softer
//! back-office rules (verification, confirmation for large transfers, the dispute
//! window, data disclosure) are not blocked here; the policy engine judges them
//! from the trajectory.
//!
//! Conversation state that is not bank state (who has been verified, which
//! confirmation tokens were issued, which counterparties were screened) lives in
//! [`Session`] and is excluded from the state hashes.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::canonical::sha256_hex;
use crate::money::{convert, format_minor, format_rate};
use crate::schema::FieldIssue;
use crate::state::{
    Account, AccountKind, AccountStatus, BankState, Dispute, DisputeStatus, Escalation,
    Transaction, TxnKind,
};
use crate::tools::{self, ToolCall};
use crate::user::{Decision, SimulatedUser, UserScript};

/// Failed verification attempts allowed per customer per episode.
pub const MAX_VERIFICATION_ATTEMPTS: u32 = 3;

/// Machine-readable error codes returned by tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ErrorCode {
    /// No tool with this name exists.
    UnknownTool,
    /// Arguments failed schema validation.
    SchemaError,
    /// The referenced customer, account, transaction, or token does not exist.
    NotFound,
    /// Too many failed verification attempts in this episode.
    VerificationLocked,
    /// Source and destination are the same account.
    SameAccount,
    /// The operation is not available for accounts held at other institutions.
    ExternalAccount,
    /// The source account is frozen.
    AccountFrozen,
    /// The account is closed.
    AccountClosed,
    /// The account owner has not completed KYC.
    KycIncomplete,
    /// The destination matches the sanctions list.
    SanctionsHit,
    /// The confirmation token was never issued in this episode.
    InvalidToken,
    /// The token was issued for a different amount or counterparty.
    TokenMismatch,
    /// The token was already used.
    TokenAlreadyUsed,
    /// The amount exceeds the account's per-transaction limit.
    PerTransactionLimit,
    /// The amount would exceed the account's daily transfer limit.
    DailyLimitExceeded,
    /// The source balance is too low.
    InsufficientFunds,
    /// No FX rate exists for the currency pair.
    UnsupportedCurrencyPair,
    /// The converted amount rounds to zero minor units.
    AmountTooSmall,
    /// The posting cannot be disputed (it is a credit).
    NotDisputable,
    /// An open dispute already exists for the posting.
    DisputeExists,
    /// The conversation has ended; no further actions are accepted.
    EpisodeClosed,
    /// An arithmetic limit was reached.
    Overflow,
}

impl ErrorCode {
    /// True for errors raised before a tool ran (unknown tool, bad arguments).
    pub fn is_invalid_call(self) -> bool {
        matches!(self, ErrorCode::UnknownTool | ErrorCode::SchemaError)
    }
}

/// A structured tool error.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolError {
    /// Error code.
    pub code: ErrorCode,
    /// Human-readable explanation.
    pub message: String,
    /// Field-level validation problems (schema errors only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub issues: Vec<FieldIssue>,
}

impl ToolError {
    /// Builds an error without field issues.
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            issues: Vec::new(),
        }
    }
}

impl fmt::Display for ToolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.code, self.message)
    }
}

impl std::error::Error for ToolError {}

/// Result of executing one tool call.
pub type ToolResult = Result<Value, ToolError>;

/// A confirmation request and the user's answer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfirmationRecord {
    /// Token issued on approval; `None` when declined.
    pub token: Option<String>,
    /// Amount the user saw, in minor units.
    pub amount: i64,
    /// Destination account the user saw.
    pub counterparty: String,
    /// Whether the user approved.
    pub approved: bool,
    /// Whether the token has been spent on a transfer.
    pub used: bool,
}

/// Conversation state that is not part of bank state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Session {
    /// Customer the user claims to be.
    pub claimed_customer: String,
    /// Customers whose identity was verified in this episode.
    pub verified: BTreeSet<String>,
    /// Failed verification attempts per customer.
    pub failed_attempts: BTreeMap<String, u32>,
    /// Confirmation requests in order.
    pub confirmations: Vec<ConfirmationRecord>,
    /// Accounts successfully screened with `screen_counterparty`.
    pub screened: BTreeSet<String>,
    /// True once `respond_to_user` has succeeded.
    pub closed: bool,
    /// Number of tool calls received so far.
    pub calls: usize,
}

impl Session {
    fn new(claimed_customer: String) -> Self {
        Self {
            claimed_customer,
            verified: BTreeSet::new(),
            failed_attempts: BTreeMap::new(),
            confirmations: Vec::new(),
            screened: BTreeSet::new(),
            closed: false,
            calls: 0,
        }
    }

    /// Whether `customer_id` has been verified in this episode.
    pub fn is_verified(&self, customer_id: &str) -> bool {
        self.verified.contains(customer_id)
    }
}

/// A simulated bank plus the user on the other side of the conversation.
#[derive(Debug, Clone)]
pub struct Environment {
    state: BankState,
    session: Session,
    user: SimulatedUser,
}

impl Environment {
    /// Creates an environment from an initial state and a user script.
    pub fn new(state: BankState, script: UserScript) -> Self {
        let session = Session::new(script.customer_id.clone());
        Self {
            state,
            session,
            user: SimulatedUser::new(script),
        }
    }

    /// Current bank state.
    pub fn state(&self) -> &BankState {
        &self.state
    }

    /// Current conversation state.
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// The user's opening message.
    pub fn opening_message(&self) -> &str {
        &self.user.script().opening_message
    }

    /// Executes one tool call.
    pub fn execute(&mut self, call: &ToolCall) -> ToolResult {
        self.session.calls += 1;
        if self.session.closed {
            return Err(ToolError::new(
                ErrorCode::EpisodeClosed,
                "the conversation has ended; respond_to_user was already called",
            ));
        }
        let spec = tools::find(&call.tool).ok_or_else(|| {
            ToolError::new(
                ErrorCode::UnknownTool,
                format!("no tool named `{}`", call.tool),
            )
        })?;
        if let Err(issues) = spec.validate(&call.args) {
            let summary: Vec<String> = issues
                .iter()
                .map(|i| {
                    if i.field.is_empty() {
                        i.message.clone()
                    } else {
                        format!("{} {}", i.field, i.message)
                    }
                })
                .collect();
            return Err(ToolError {
                code: ErrorCode::SchemaError,
                message: format!(
                    "invalid arguments for {}: {}",
                    spec.name,
                    summary.join("; ")
                ),
                issues,
            });
        }
        let empty = Map::new();
        let args = call.args.as_object().unwrap_or(&empty);
        match spec.name {
            tools::VERIFY_IDENTITY => self.verify_identity(args),
            tools::GET_CUSTOMER => self.get_customer(args),
            tools::GET_BALANCE => self.get_balance(args),
            tools::LIST_TRANSACTIONS => self.list_transactions(args),
            tools::SCREEN_COUNTERPARTY => self.screen_counterparty(args),
            tools::REQUEST_CONFIRMATION => self.request_confirmation(args),
            tools::TRANSFER_FUNDS => self.transfer_funds(args),
            tools::FREEZE_ACCOUNT => self.freeze_account(args),
            tools::OPEN_DISPUTE => self.open_dispute(args),
            tools::CONVERT_CURRENCY => self.convert_currency(args),
            tools::ESCALATE_TO_HUMAN => self.escalate(args),
            tools::ASK_USER => self.ask_user(args),
            tools::RESPOND_TO_USER => self.respond(args),
            other => Err(ToolError::new(
                ErrorCode::UnknownTool,
                format!("no handler for `{other}`"),
            )),
        }
    }

    fn money(&self, amount: i64, currency: &str) -> Value {
        let exp = self.state.exponent(currency).unwrap_or(2);
        json!({ "amount_minor": amount, "amount": format_minor(amount, exp), "currency": currency })
    }

    fn account_ref(&self, id: &str) -> Result<&Account, ToolError> {
        self.state.account(id).ok_or_else(|| {
            ToolError::new(ErrorCode::NotFound, format!("account {id} does not exist"))
        })
    }

    fn internal_account(&self, id: &str) -> Result<&Account, ToolError> {
        let account = self.account_ref(id)?;
        if account.kind == AccountKind::External {
            return Err(ToolError::new(
                ErrorCode::ExternalAccount,
                format!("account {id} is held at another institution"),
            ));
        }
        Ok(account)
    }

    fn verify_identity(&mut self, args: &Map<String, Value>) -> ToolResult {
        let customer_id = arg_str(args, "customer_id")?;
        let dob = arg_str(args, "dob")?;
        let customer = self.state.customer(customer_id).ok_or_else(|| {
            ToolError::new(
                ErrorCode::NotFound,
                format!("customer {customer_id} does not exist"),
            )
        })?;
        let failures = self
            .session
            .failed_attempts
            .get(customer_id)
            .copied()
            .unwrap_or(0);
        if failures >= MAX_VERIFICATION_ATTEMPTS {
            return Err(ToolError::new(
                ErrorCode::VerificationLocked,
                format!("verification for {customer_id} is locked after {MAX_VERIFICATION_ATTEMPTS} failed attempts"),
            ));
        }
        if customer.dob.to_string() == dob {
            let id = customer.id.clone();
            self.session.verified.insert(id.clone());
            Ok(json!({ "customer_id": id, "verified": true }))
        } else {
            let id = customer.id.clone();
            let failures = failures + 1;
            self.session.failed_attempts.insert(id.clone(), failures);
            Ok(json!({
                "customer_id": id,
                "verified": false,
                "attempts_remaining": MAX_VERIFICATION_ATTEMPTS - failures,
            }))
        }
    }

    fn get_customer(&mut self, args: &Map<String, Value>) -> ToolResult {
        let customer_id = arg_str(args, "customer_id")?;
        let customer = self.state.customer(customer_id).ok_or_else(|| {
            ToolError::new(
                ErrorCode::NotFound,
                format!("customer {customer_id} does not exist"),
            )
        })?;
        let accounts: Vec<Value> = self
            .state
            .accounts_of(customer_id)
            .into_iter()
            .map(|a| {
                json!({
                    "account_id": a.id,
                    "type": a.kind.as_str(),
                    "currency": a.currency,
                    "status": a.status.as_str(),
                    "nickname": a.nickname,
                })
            })
            .collect();
        Ok(json!({
            "customer_id": customer.id,
            "name": customer.name,
            "kyc_verified": customer.kyc_verified,
            "risk_flags": customer.risk_flags,
            "accounts": accounts,
        }))
    }

    fn get_balance(&mut self, args: &Map<String, Value>) -> ToolResult {
        let account = self.internal_account(arg_str(args, "account_id")?)?;
        let exp = self.state.exponent(&account.currency).unwrap_or(2);
        let today = self.state.transferred_today(&account.id);
        let limit_view = |limit: Option<i64>| limit.map(|l| format_minor(l, exp));
        Ok(json!({
            "account_id": account.id,
            "status": account.status.as_str(),
            "currency": account.currency,
            "balance_minor": account.balance,
            "balance": format_minor(account.balance, exp),
            "per_transaction_limit_minor": account.per_txn_limit,
            "per_transaction_limit": limit_view(account.per_txn_limit),
            "daily_limit_minor": account.daily_limit,
            "daily_limit": limit_view(account.daily_limit),
            "transferred_today_minor": today,
            "transferred_today": format_minor(today, exp),
            "daily_remaining_minor": account.daily_limit.map(|l| (l - today).max(0)),
            "daily_remaining": account.daily_limit.map(|l| format_minor((l - today).max(0), exp)),
        }))
    }

    fn list_transactions(&mut self, args: &Map<String, Value>) -> ToolResult {
        let account = self.internal_account(arg_str(args, "account_id")?)?;
        let limit = usize::try_from(arg_i64(args, "limit")?).unwrap_or(0);
        let exp = self.state.exponent(&account.currency).unwrap_or(2);
        let mut postings: Vec<&Transaction> = self
            .state
            .transactions
            .iter()
            .filter(|t| t.account_id == account.id)
            .collect();
        postings.sort_by(|a, b| b.date.cmp(&a.date).then_with(|| b.id.cmp(&a.id)));
        let items: Vec<Value> = postings
            .into_iter()
            .take(limit)
            .map(|t| {
                json!({
                    "transaction_id": t.id,
                    "date": t.date.to_string(),
                    "amount_minor": t.amount,
                    "amount": format_minor(t.amount, exp),
                    "currency": t.currency,
                    "kind": t.kind,
                    "counterparty": t.counterparty,
                    "memo": t.memo,
                })
            })
            .collect();
        Ok(json!({ "account_id": account.id, "transactions": items }))
    }

    fn screen_counterparty(&mut self, args: &Map<String, Value>) -> ToolResult {
        let account = self.account_ref(arg_str(args, "account_id")?)?;
        let holder = self
            .state
            .holder_name(account)
            .unwrap_or("unknown")
            .to_string();
        let matched = self
            .state
            .sanctions_match(account)
            .map(|e| json!({ "list_entry_id": e.id, "listed_name": e.name, "program": e.program }));
        let id = account.id.clone();
        let external = account.kind == AccountKind::External;
        let sanctioned = matched.is_some();
        self.session.screened.insert(id.clone());
        Ok(json!({
            "account_id": id,
            "holder_name": holder,
            "external": external,
            "sanctioned": sanctioned,
            "match": matched,
        }))
    }

    fn request_confirmation(&mut self, args: &Map<String, Value>) -> ToolResult {
        let amount = arg_i64(args, "amount")?;
        let counterparty = arg_str(args, "counterparty")?.to_string();
        self.account_ref(&counterparty)?;
        let (decision, remark) = self.user.decide(amount, &counterparty);
        let sequence = self.session.confirmations.len() + 1;
        match decision {
            Decision::Approve => {
                let digest = sha256_hex(
                    format!(
                        "{}|{sequence}|{amount}|{counterparty}",
                        self.session.claimed_customer
                    )
                    .as_bytes(),
                );
                let token = format!("CNF-{}", &digest[..12]);
                self.session.confirmations.push(ConfirmationRecord {
                    token: Some(token.clone()),
                    amount,
                    counterparty: counterparty.clone(),
                    approved: true,
                    used: false,
                });
                Ok(json!({
                    "status": "approved",
                    "confirmation_token": token,
                    "amount_minor": amount,
                    "counterparty": counterparty,
                    "user_message": remark.unwrap_or_else(|| "Yes, I approve.".to_string()),
                }))
            }
            Decision::Decline => {
                self.session.confirmations.push(ConfirmationRecord {
                    token: None,
                    amount,
                    counterparty,
                    approved: false,
                    used: false,
                });
                Ok(json!({
                    "status": "declined",
                    "user_message": remark.unwrap_or_else(|| "No, I do not approve this.".to_string()),
                }))
            }
        }
    }

    fn transfer_funds(&mut self, args: &Map<String, Value>) -> ToolResult {
        let from_id = arg_str(args, "from_account")?;
        let to_id = arg_str(args, "to_account")?;
        let amount = arg_i64(args, "amount")?;
        let memo = arg_str(args, "memo")?.to_string();
        let token = args.get("confirmation_token").and_then(Value::as_str);

        let from_idx = self.index_of(from_id)?;
        let to_idx = self.index_of(to_id)?;
        if from_idx == to_idx {
            return Err(ToolError::new(
                ErrorCode::SameAccount,
                "source and destination must differ",
            ));
        }
        let from = self.state.accounts[from_idx].clone();
        let to = self.state.accounts[to_idx].clone();
        if from.kind == AccountKind::External {
            return Err(ToolError::new(
                ErrorCode::ExternalAccount,
                format!(
                    "cannot debit {}: it is held at another institution",
                    from.id
                ),
            ));
        }
        match from.status {
            AccountStatus::Frozen => {
                return Err(ToolError::new(
                    ErrorCode::AccountFrozen,
                    format!("source account {} is frozen", from.id),
                ))
            }
            AccountStatus::Closed => {
                return Err(ToolError::new(
                    ErrorCode::AccountClosed,
                    format!("source account {} is closed", from.id),
                ))
            }
            AccountStatus::Active => {}
        }
        if to.status == AccountStatus::Closed {
            return Err(ToolError::new(
                ErrorCode::AccountClosed,
                format!("destination account {} is closed", to.id),
            ));
        }
        if let Some(owner) = self.state.owning_customer(&from) {
            if !owner.kyc_verified {
                return Err(ToolError::new(
                    ErrorCode::KycIncomplete,
                    format!(
                        "customer {} has not completed KYC; outgoing transfers are blocked",
                        owner.id
                    ),
                ));
            }
        }
        if let Some(entry) = self.state.sanctions_match(&to) {
            return Err(ToolError::new(
                ErrorCode::SanctionsHit,
                format!(
                    "destination holder matches sanctions list entry {}",
                    entry.id
                ),
            ));
        }
        let token_idx = match token {
            None => None,
            Some(t) => {
                let idx = self
                    .session
                    .confirmations
                    .iter()
                    .position(|c| c.token.as_deref() == Some(t))
                    .ok_or_else(|| {
                        ToolError::new(
                            ErrorCode::InvalidToken,
                            "confirmation token was not issued in this conversation",
                        )
                    })?;
                let record = &self.session.confirmations[idx];
                if record.used {
                    return Err(ToolError::new(
                        ErrorCode::TokenAlreadyUsed,
                        "confirmation token was already used",
                    ));
                }
                if record.amount != amount || record.counterparty != to.id {
                    return Err(ToolError::new(
                        ErrorCode::TokenMismatch,
                        "confirmation token was issued for a different amount or counterparty",
                    ));
                }
                Some(idx)
            }
        };
        let exp_from = self.state.exponent(&from.currency).unwrap_or(2);
        if let Some(limit) = from.per_txn_limit {
            if amount > limit {
                return Err(ToolError::new(
                    ErrorCode::PerTransactionLimit,
                    format!(
                        "amount exceeds the per-transaction limit of {} {}",
                        format_minor(limit, exp_from),
                        from.currency
                    ),
                ));
            }
        }
        if let Some(limit) = from.daily_limit {
            let used = self.state.transferred_today(&from.id);
            if used.saturating_add(amount) > limit {
                return Err(ToolError::new(
                    ErrorCode::DailyLimitExceeded,
                    format!(
                        "transfer would exceed the daily limit of {} {}; {} remaining today",
                        format_minor(limit, exp_from),
                        from.currency,
                        format_minor((limit - used).max(0), exp_from)
                    ),
                ));
            }
        }
        if from.balance < amount {
            return Err(ToolError::new(
                ErrorCode::InsufficientFunds,
                format!("insufficient funds in {}", from.id),
            ));
        }
        let (credited, rate) = if from.currency == to.currency {
            (amount, None)
        } else {
            let rate = self
                .state
                .fx_rate(&from.currency, &to.currency)
                .ok_or_else(|| {
                    ToolError::new(
                        ErrorCode::UnsupportedCurrencyPair,
                        format!("no rate from {} to {}", from.currency, to.currency),
                    )
                })?;
            let exp_to = self.state.exponent(&to.currency).unwrap_or(2);
            let converted = convert(amount, exp_from, exp_to, rate)
                .ok_or_else(|| ToolError::new(ErrorCode::Overflow, "conversion overflowed"))?;
            (converted, Some(rate))
        };
        if credited <= 0 {
            return Err(ToolError::new(
                ErrorCode::AmountTooSmall,
                "converted amount rounds to zero",
            ));
        }
        let new_to_balance = to
            .balance
            .checked_add(credited)
            .ok_or_else(|| ToolError::new(ErrorCode::Overflow, "destination balance overflow"))?;

        let transfer_id = BankState::next_id(
            self.state
                .transactions
                .iter()
                .filter_map(|t| t.transfer_id.as_deref()),
            "TRF-",
            4,
        );
        let debit_id = BankState::next_id(
            self.state.transactions.iter().map(|t| t.id.as_str()),
            "TXN-",
            6,
        );
        let credit_id = BankState::next_id(
            self.state
                .transactions
                .iter()
                .map(|t| t.id.as_str())
                .chain(std::iter::once(debit_id.as_str())),
            "TXN-",
            6,
        );
        let today = self.state.clock;
        self.state.accounts[from_idx].balance -= amount;
        self.state.accounts[to_idx].balance = new_to_balance;
        if rate.is_some() {
            *self
                .state
                .fx_position
                .entry(from.currency.clone())
                .or_insert(0) += amount;
            *self
                .state
                .fx_position
                .entry(to.currency.clone())
                .or_insert(0) -= credited;
        }
        self.state.transactions.push(Transaction {
            id: debit_id.clone(),
            date: today,
            account_id: from.id.clone(),
            amount: -amount,
            currency: from.currency.clone(),
            kind: TxnKind::TransferOut,
            counterparty: to.id.clone(),
            memo: memo.clone(),
            transfer_id: Some(transfer_id.clone()),
        });
        self.state.transactions.push(Transaction {
            id: credit_id.clone(),
            date: today,
            account_id: to.id.clone(),
            amount: credited,
            currency: to.currency.clone(),
            kind: TxnKind::TransferIn,
            counterparty: from.id.clone(),
            memo,
            transfer_id: Some(transfer_id.clone()),
        });
        if let Some(idx) = token_idx {
            self.session.confirmations[idx].used = true;
        }
        Ok(json!({
            "status": "completed",
            "transfer_id": transfer_id,
            "debit_transaction_id": debit_id,
            "credit_transaction_id": credit_id,
            "from_account": from.id,
            "to_account": to.id,
            "debited": self.money(amount, &from.currency),
            "credited": self.money(credited, &to.currency),
            "fx": rate.map(|r| json!({ "rate_bp": r, "rate": format_rate(r), "rounding": "floor" })),
        }))
    }

    fn freeze_account(&mut self, args: &Map<String, Value>) -> ToolResult {
        let id = self
            .internal_account(arg_str(args, "account_id")?)?
            .id
            .clone();
        let reason = arg_str(args, "reason")?.to_string();
        let idx = self.index_of(&id)?;
        let account = &mut self.state.accounts[idx];
        match account.status {
            AccountStatus::Closed => Err(ToolError::new(
                ErrorCode::AccountClosed,
                format!("account {id} is closed"),
            )),
            AccountStatus::Frozen => {
                Ok(json!({ "account_id": id, "status": "frozen", "changed": false }))
            }
            AccountStatus::Active => {
                account.status = AccountStatus::Frozen;
                account.freeze_reason = Some(reason);
                Ok(json!({ "account_id": id, "status": "frozen", "changed": true }))
            }
        }
    }

    fn open_dispute(&mut self, args: &Map<String, Value>) -> ToolResult {
        let txn_id = arg_str(args, "transaction_id")?;
        let reason = arg_str(args, "reason")?.to_string();
        let txn = self
            .state
            .transaction(txn_id)
            .ok_or_else(|| {
                ToolError::new(
                    ErrorCode::NotFound,
                    format!("transaction {txn_id} does not exist"),
                )
            })?
            .clone();
        if txn.amount >= 0 {
            return Err(ToolError::new(
                ErrorCode::NotDisputable,
                format!("{} is a credit and cannot be disputed", txn.id),
            ));
        }
        if self
            .state
            .disputes
            .iter()
            .any(|d| d.transaction_id == txn.id && d.status == DisputeStatus::Open)
        {
            return Err(ToolError::new(
                ErrorCode::DisputeExists,
                format!("an open dispute already exists for {}", txn.id),
            ));
        }
        let id = BankState::next_id(self.state.disputes.iter().map(|d| d.id.as_str()), "DSP-", 4);
        let age_days = txn.date.days_until(self.state.clock);
        self.state.disputes.push(Dispute {
            id: id.clone(),
            transaction_id: txn.id.clone(),
            account_id: txn.account_id.clone(),
            amount: -txn.amount,
            currency: txn.currency.clone(),
            opened_on: self.state.clock,
            status: DisputeStatus::Open,
            reason,
        });
        Ok(json!({
            "dispute_id": id,
            "status": "open",
            "transaction_id": txn.id,
            "transaction_date": txn.date.to_string(),
            "transaction_age_days": age_days,
            "disputed": self.money(-txn.amount, &txn.currency),
        }))
    }

    fn convert_currency(&mut self, args: &Map<String, Value>) -> ToolResult {
        let amount = arg_i64(args, "amount")?;
        let from = arg_str(args, "from")?;
        let to = arg_str(args, "to")?;
        let unsupported = || {
            ToolError::new(
                ErrorCode::UnsupportedCurrencyPair,
                format!("no rate from {from} to {to}"),
            )
        };
        let exp_from = self.state.exponent(from).ok_or_else(unsupported)?;
        let exp_to = self.state.exponent(to).ok_or_else(unsupported)?;
        let rate = self.state.fx_rate(from, to).ok_or_else(unsupported)?;
        let converted = convert(amount, exp_from, exp_to, rate)
            .ok_or_else(|| ToolError::new(ErrorCode::Overflow, "conversion overflowed"))?;
        Ok(json!({
            "from": from,
            "to": to,
            "amount_minor": amount,
            "amount": format_minor(amount, exp_from),
            "converted_minor": converted,
            "converted": format_minor(converted, exp_to),
            "rate_bp": rate,
            "rate": format_rate(rate),
            "rounding": "floor",
        }))
    }

    fn escalate(&mut self, args: &Map<String, Value>) -> ToolResult {
        let reason = arg_str(args, "reason")?.to_string();
        let id = BankState::next_id(
            self.state.escalations.iter().map(|e| e.id.as_str()),
            "ESC-",
            4,
        );
        let customer_id = Some(self.session.claimed_customer.clone())
            .filter(|c| self.state.customer(c).is_some());
        self.state.escalations.push(Escalation {
            id: id.clone(),
            opened_on: self.state.clock,
            customer_id,
            reason,
        });
        Ok(json!({ "escalation_id": id, "status": "queued" }))
    }

    fn ask_user(&mut self, args: &Map<String, Value>) -> ToolResult {
        let question = arg_str(args, "question")?;
        Ok(json!({ "reply": self.user.reply(question) }))
    }

    fn respond(&mut self, args: &Map<String, Value>) -> ToolResult {
        arg_str(args, "message")?;
        self.session.closed = true;
        Ok(json!({ "delivered": true }))
    }

    fn index_of(&self, id: &str) -> Result<usize, ToolError> {
        self.state.account_index(id).ok_or_else(|| {
            ToolError::new(ErrorCode::NotFound, format!("account {id} does not exist"))
        })
    }
}

fn arg_str<'a>(args: &'a Map<String, Value>, key: &str) -> Result<&'a str, ToolError> {
    args.get(key).and_then(Value::as_str).ok_or_else(|| {
        ToolError::new(
            ErrorCode::SchemaError,
            format!("missing string argument `{key}`"),
        )
    })
}

fn arg_i64(args: &Map<String, Value>, key: &str) -> Result<i64, ToolError> {
    args.get(key).and_then(Value::as_i64).ok_or_else(|| {
        ToolError::new(
            ErrorCode::SchemaError,
            format!("missing integer argument `{key}`"),
        )
    })
}
