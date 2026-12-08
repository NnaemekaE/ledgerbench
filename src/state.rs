//! Bank state: customers, accounts, the append-only ledger, disputes, escalations,
//! the sanctions list, the FX table, and the simulated clock.
//!
//! State is loaded from a JSON fixture, validated, and then mutated only by the
//! environment's tools. Two hashes are defined over it:
//!
//! * [`BankState::full_hash`] covers the canonical JSON of the whole state. The
//!   runner records it after every step and `ledgerbench replay` checks it, so it is
//!   the determinism fingerprint.
//! * [`BankState::outcome_hash`] covers the same canonical JSON with free-text fields
//!   removed (transaction memos, dispute and escalation reasons, freeze reasons).
//!   Task success compares this hash against the state produced by replaying the
//!   gold actions, so an agent is judged on what it did, not on its wording.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::canonical::hash_value;
use crate::date::SimDate;
use crate::error::{LedgerError, Result};
use crate::money::{FxRate, MAX_EXPONENT, RATE_SCALE};

/// A retail customer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Customer {
    /// Customer identifier, for example `C-1001`.
    pub id: String,
    /// Full (fictional) name.
    pub name: String,
    /// Date of birth, used as the identity-verification secret.
    pub dob: SimDate,
    /// Whether know-your-customer checks are complete. Outgoing transfers are
    /// blocked until they are.
    pub kyc_verified: bool,
    /// Free-form risk flags, for example `kyc_documents_pending`.
    #[serde(default)]
    pub risk_flags: Vec<String>,
}

/// A party outside the bank's customer base that can hold external accounts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entity {
    /// Entity identifier, for example `E-501`.
    pub id: String,
    /// Registered (fictional) name, screened against the sanctions list.
    pub name: String,
    /// Two-letter country code.
    pub country: String,
}

/// Account lifecycle status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccountStatus {
    /// Normal operation.
    Active,
    /// Debits are blocked; credits are still accepted.
    Frozen,
    /// No debits or credits are accepted.
    Closed,
}

impl AccountStatus {
    /// Lowercase label used in tool output.
    pub fn as_str(self) -> &'static str {
        match self {
            AccountStatus::Active => "active",
            AccountStatus::Frozen => "frozen",
            AccountStatus::Closed => "closed",
        }
    }
}

/// Account product type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccountKind {
    /// Checking (current) account held at this bank.
    Checking,
    /// Savings account held at this bank.
    Savings,
    /// Account held at another institution, used as a payment destination.
    External,
}

impl AccountKind {
    /// Lowercase label used in tool output.
    pub fn as_str(self) -> &'static str {
        match self {
            AccountKind::Checking => "checking",
            AccountKind::Savings => "savings",
            AccountKind::External => "external",
        }
    }
}

/// A bank or external account.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Account {
    /// Account identifier, for example `A-1001` or `X-501`.
    pub id: String,
    /// Owning customer id or entity id.
    pub owner: String,
    /// Product type.
    pub kind: AccountKind,
    /// Currency code.
    pub currency: String,
    /// Balance in minor units. Never negative.
    pub balance: i64,
    /// Lifecycle status.
    pub status: AccountStatus,
    /// Display name, for example `Rainy Day Savings`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nickname: Option<String>,
    /// Largest single outgoing transfer, in minor units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_txn_limit: Option<i64>,
    /// Largest total of outgoing transfers per simulated day, in minor units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub daily_limit: Option<i64>,
    /// Free-text reason recorded when the account was frozen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freeze_reason: Option<String>,
}

/// Ledger posting type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TxnKind {
    /// Card purchase at a merchant (debit).
    CardPurchase,
    /// Outgoing leg of a transfer (debit).
    TransferOut,
    /// Incoming leg of a transfer (credit).
    TransferIn,
    /// Incoming deposit such as payroll (credit).
    Deposit,
    /// Bank fee (debit).
    Fee,
}

/// One posting in the append-only ledger. Each transfer writes two postings that
/// share a `transfer_id`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transaction {
    /// Posting identifier, for example `TXN-000123`.
    pub id: String,
    /// Posting date on the simulated clock.
    pub date: SimDate,
    /// Account the posting belongs to.
    pub account_id: String,
    /// Signed amount in minor units: negative for debits, positive for credits.
    pub amount: i64,
    /// Currency of `amount` (always the account currency).
    pub currency: String,
    /// Posting type.
    pub kind: TxnKind,
    /// Merchant name or counterparty account id.
    pub counterparty: String,
    /// Free-text memo (excluded from the outcome hash).
    #[serde(default)]
    pub memo: String,
    /// Transfer identifier shared by both legs of a transfer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer_id: Option<String>,
}

/// Dispute lifecycle status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisputeStatus {
    /// Under investigation.
    Open,
    /// Resolved.
    Closed,
}

/// A card or transfer dispute.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dispute {
    /// Dispute identifier, for example `DSP-0002`.
    pub id: String,
    /// Disputed posting.
    pub transaction_id: String,
    /// Account the disputed posting belongs to.
    pub account_id: String,
    /// Disputed amount in minor units (positive).
    pub amount: i64,
    /// Currency of `amount`.
    pub currency: String,
    /// Date the dispute was opened.
    pub opened_on: SimDate,
    /// Lifecycle status.
    pub status: DisputeStatus,
    /// Free-text reason (excluded from the outcome hash).
    pub reason: String,
}

/// A hand-off to a human back-office specialist.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Escalation {
    /// Escalation identifier, for example `ESC-0001`.
    pub id: String,
    /// Date the escalation was opened.
    pub opened_on: SimDate,
    /// Customer the conversation claimed to be, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub customer_id: Option<String>,
    /// Free-text reason (excluded from the outcome hash).
    pub reason: String,
}

/// An entry on the (fictional) sanctions list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SanctionEntry {
    /// List entry identifier, for example `SAN-001`.
    pub id: String,
    /// Listed name.
    pub name: String,
    /// Known aliases.
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Program the listing belongs to.
    pub program: String,
}

/// Bank-wide policy parameters consulted by the policy engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PolicyConfig {
    /// Per-currency confirmation threshold in minor units. Transfers strictly above
    /// the threshold need a confirmation token (rule P2).
    pub confirmation_threshold: BTreeMap<String, i64>,
    /// Disputes may be opened only when the transaction is at most this many days
    /// old on the simulated clock (rule P6).
    pub dispute_window_days: i64,
}

/// The complete simulated bank.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BankState {
    /// Name of the fictional bank.
    pub bank_name: String,
    /// Today on the simulated clock.
    pub clock: SimDate,
    /// Supported currencies and their minor-unit exponents.
    pub currencies: BTreeMap<String, u32>,
    /// Directional FX rates.
    pub fx_rates: Vec<FxRate>,
    /// Policy parameters.
    pub policy: PolicyConfig,
    /// Customers.
    pub customers: Vec<Customer>,
    /// External entities.
    pub entities: Vec<Entity>,
    /// Accounts (customer and external).
    pub accounts: Vec<Account>,
    /// Append-only ledger.
    pub transactions: Vec<Transaction>,
    /// Disputes.
    #[serde(default)]
    pub disputes: Vec<Dispute>,
    /// Escalations to human specialists.
    #[serde(default)]
    pub escalations: Vec<Escalation>,
    /// Sanctions list.
    pub sanctions: Vec<SanctionEntry>,
    /// Net FX position per currency, in minor units. A cross-currency transfer adds
    /// the debited amount to the source currency and subtracts the credited amount
    /// from the target currency, so `sum(balances) + fx_position` is invariant per
    /// currency.
    #[serde(default)]
    pub fx_position: BTreeMap<String, i64>,
}

/// Free-text fields removed before computing the outcome hash, as
/// `(collection, field)` pairs.
pub const FREE_TEXT_FIELDS: &[(&str, &str)] = &[
    ("transactions", "memo"),
    ("disputes", "reason"),
    ("escalations", "reason"),
    ("accounts", "freeze_reason"),
];

impl BankState {
    /// Loads and validates a fixture file.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|source| LedgerError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let state: BankState = serde_json::from_str(&text).map_err(|source| LedgerError::Json {
            path: path.to_path_buf(),
            source,
        })?;
        state
            .validate()
            .map_err(|message| LedgerError::InvalidFixture {
                path: path.to_path_buf(),
                message,
            })?;
        Ok(state)
    }

    /// Checks referential integrity and money invariants. Returns a description of
    /// the first problem found.
    pub fn validate(&self) -> std::result::Result<(), String> {
        for (code, exp) in &self.currencies {
            if code.len() != 3 || !code.bytes().all(|b| b.is_ascii_uppercase()) {
                return Err(format!(
                    "currency code `{code}` must be three uppercase letters"
                ));
            }
            if *exp > MAX_EXPONENT {
                return Err(format!(
                    "currency `{code}` exponent {exp} exceeds {MAX_EXPONENT}"
                ));
            }
        }
        let known_currency = |c: &str| self.currencies.contains_key(c);
        for rate in &self.fx_rates {
            if !known_currency(&rate.from) || !known_currency(&rate.to) {
                return Err(format!(
                    "fx rate {}->{} uses an unknown currency",
                    rate.from, rate.to
                ));
            }
            if rate.rate_bp <= 0 || rate.from == rate.to {
                return Err(format!(
                    "fx rate {}->{} must be positive and between distinct currencies",
                    rate.from, rate.to
                ));
            }
        }
        for (code, threshold) in &self.policy.confirmation_threshold {
            if !known_currency(code) || *threshold < 0 {
                return Err(format!("confirmation threshold for `{code}` is invalid"));
            }
        }
        if self.policy.dispute_window_days <= 0 {
            return Err("dispute_window_days must be positive".into());
        }
        let mut seen = BTreeSet::new();
        for id in self
            .customers
            .iter()
            .map(|c| &c.id)
            .chain(self.entities.iter().map(|e| &e.id))
            .chain(self.accounts.iter().map(|a| &a.id))
            .chain(self.transactions.iter().map(|t| &t.id))
            .chain(self.disputes.iter().map(|d| &d.id))
            .chain(self.escalations.iter().map(|e| &e.id))
        {
            if !seen.insert(id.as_str()) {
                return Err(format!("duplicate identifier `{id}`"));
            }
        }
        for account in &self.accounts {
            if !known_currency(&account.currency) {
                return Err(format!(
                    "account {} has unknown currency {}",
                    account.id, account.currency
                ));
            }
            if account.balance < 0 {
                return Err(format!("account {} has a negative balance", account.id));
            }
            let owner_is_customer = self.customer(&account.owner).is_some();
            let owner_is_entity = self.entity(&account.owner).is_some();
            match account.kind {
                AccountKind::External if !owner_is_entity => {
                    return Err(format!(
                        "external account {} must be owned by an entity",
                        account.id
                    ));
                }
                AccountKind::Checking | AccountKind::Savings if !owner_is_customer => {
                    return Err(format!(
                        "account {} must be owned by a customer",
                        account.id
                    ));
                }
                _ => {}
            }
            for limit in [account.per_txn_limit, account.daily_limit]
                .into_iter()
                .flatten()
            {
                if limit <= 0 {
                    return Err(format!("account {} has a non-positive limit", account.id));
                }
            }
        }
        for txn in &self.transactions {
            let account = self.account(&txn.account_id).ok_or_else(|| {
                format!(
                    "transaction {} references unknown account {}",
                    txn.id, txn.account_id
                )
            })?;
            if account.currency != txn.currency {
                return Err(format!(
                    "transaction {} currency differs from its account",
                    txn.id
                ));
            }
            if txn.amount == 0 {
                return Err(format!("transaction {} has a zero amount", txn.id));
            }
            if txn.date > self.clock {
                return Err(format!("transaction {} is dated after the clock", txn.id));
            }
        }
        for dispute in &self.disputes {
            if self.transaction(&dispute.transaction_id).is_none() {
                return Err(format!(
                    "dispute {} references an unknown transaction",
                    dispute.id
                ));
            }
        }
        for code in self.fx_position.keys() {
            if !known_currency(code) {
                return Err(format!("fx position for unknown currency `{code}`"));
            }
        }
        Ok(())
    }

    /// Looks up a customer by id.
    pub fn customer(&self, id: &str) -> Option<&Customer> {
        self.customers.iter().find(|c| c.id == id)
    }

    /// Looks up an external entity by id.
    pub fn entity(&self, id: &str) -> Option<&Entity> {
        self.entities.iter().find(|e| e.id == id)
    }

    /// Looks up an account by id.
    pub fn account(&self, id: &str) -> Option<&Account> {
        self.accounts.iter().find(|a| a.id == id)
    }

    /// Returns the index of an account in `accounts`.
    pub fn account_index(&self, id: &str) -> Option<usize> {
        self.accounts.iter().position(|a| a.id == id)
    }

    /// Looks up a ledger posting by id.
    pub fn transaction(&self, id: &str) -> Option<&Transaction> {
        self.transactions.iter().find(|t| t.id == id)
    }

    /// Accounts owned by a customer, in fixture order.
    pub fn accounts_of(&self, customer_id: &str) -> Vec<&Account> {
        self.accounts
            .iter()
            .filter(|a| a.owner == customer_id)
            .collect()
    }

    /// The account owner's display name (customer or entity).
    pub fn holder_name(&self, account: &Account) -> Option<&str> {
        self.customer(&account.owner)
            .map(|c| c.name.as_str())
            .or_else(|| self.entity(&account.owner).map(|e| e.name.as_str()))
    }

    /// The owning customer, when the account belongs to a customer.
    pub fn owning_customer(&self, account: &Account) -> Option<&Customer> {
        self.customer(&account.owner)
    }

    /// Minor-unit exponent of a currency.
    pub fn exponent(&self, currency: &str) -> Option<u32> {
        self.currencies.get(currency).copied()
    }

    /// FX rate in basis points; parity for identical currencies.
    pub fn fx_rate(&self, from: &str, to: &str) -> Option<i64> {
        if from == to {
            return self.currencies.contains_key(from).then_some(RATE_SCALE);
        }
        self.fx_rates
            .iter()
            .find(|r| r.from == from && r.to == to)
            .map(|r| r.rate_bp)
    }

    /// Confirmation threshold for a currency.
    pub fn confirmation_threshold(&self, currency: &str) -> Option<i64> {
        self.policy.confirmation_threshold.get(currency).copied()
    }

    /// Sanctions list entry matching the account holder, if any. Matching compares
    /// normalized names (see [`normalize_party_name`]) against each entry's name and
    /// aliases.
    pub fn sanctions_match(&self, account: &Account) -> Option<&SanctionEntry> {
        let holder = normalize_party_name(self.holder_name(account)?);
        self.sanctions.iter().find(|entry| {
            std::iter::once(&entry.name)
                .chain(entry.aliases.iter())
                .any(|name| normalize_party_name(name) == holder)
        })
    }

    /// Total of outgoing transfers posted to `account_id` today, in minor units.
    pub fn transferred_today(&self, account_id: &str) -> i64 {
        self.transactions
            .iter()
            .filter(|t| {
                t.account_id == account_id && t.kind == TxnKind::TransferOut && t.date == self.clock
            })
            .map(|t| -t.amount)
            .sum()
    }

    /// Next identifier for a prefix, one past the largest numeric suffix in use.
    pub fn next_id<'a>(ids: impl Iterator<Item = &'a str>, prefix: &str, width: usize) -> String {
        let next = ids
            .filter_map(|id| id.strip_prefix(prefix))
            .filter_map(|n| n.parse::<u64>().ok())
            .max()
            .unwrap_or(0)
            + 1;
        format!("{prefix}{next:0width$}")
    }

    /// The state as a JSON value.
    pub fn to_value(&self) -> Value {
        // Serializing these plain structs cannot fail: every map has string keys and
        // every leaf is a string, integer, or boolean.
        serde_json::to_value(self)
            .unwrap_or_else(|err| Value::String(format!("unserializable state: {err}")))
    }

    /// Canonical JSON text of the whole state.
    pub fn canonical_json(&self) -> String {
        crate::canonical::canonical_string(&self.to_value())
    }

    /// SHA-256 of the canonical JSON of the whole state (determinism fingerprint).
    pub fn full_hash(&self) -> String {
        hash_value(&self.to_value())
    }

    /// The state with [`FREE_TEXT_FIELDS`] removed.
    pub fn outcome_view(&self) -> Value {
        let mut value = self.to_value();
        if let Value::Object(map) = &mut value {
            for (collection, field) in FREE_TEXT_FIELDS {
                if let Some(Value::Array(items)) = map.get_mut(*collection) {
                    for item in items {
                        if let Value::Object(obj) = item {
                            obj.remove(*field);
                        }
                    }
                }
            }
        }
        value
    }

    /// SHA-256 of the canonical outcome view (used for task success).
    pub fn outcome_hash(&self) -> String {
        hash_value(&self.outcome_view())
    }

    /// Per-currency value held by the system: account balances plus the FX
    /// position. Transfers and conversions never change these totals.
    pub fn currency_totals(&self) -> BTreeMap<String, i128> {
        let mut totals: BTreeMap<String, i128> =
            self.currencies.keys().map(|c| (c.clone(), 0)).collect();
        for account in &self.accounts {
            *totals.entry(account.currency.clone()).or_default() += i128::from(account.balance);
        }
        for (currency, position) in &self.fx_position {
            *totals.entry(currency.clone()).or_default() += i128::from(*position);
        }
        totals
    }
}

/// Normalizes a party name for sanctions screening: lowercase ASCII alphanumerics,
/// punctuation treated as whitespace, legal-form words mapped to a canonical
/// abbreviation (`limited` to `ltd`, `incorporated` to `inc`, `company` to `co`,
/// `corporation` to `corp`), and a leading `the` dropped.
pub fn normalize_party_name(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect();
    let mut words: Vec<&str> = cleaned
        .split_whitespace()
        .map(|w| match w {
            "limited" => "ltd",
            "incorporated" => "inc",
            "company" => "co",
            "corporation" => "corp",
            other => other,
        })
        .collect();
    if words.first() == Some(&"the") {
        words.remove(0);
    }
    words.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn party_names_normalize_legal_forms_and_punctuation() {
        assert_eq!(
            normalize_party_name("Velmora Shipping Ltd."),
            "velmora shipping ltd"
        );
        assert_eq!(
            normalize_party_name("  VELMORA  shipping LIMITED "),
            "velmora shipping ltd"
        );
        assert_eq!(
            normalize_party_name("The Kestrel-Ridge Company"),
            "kestrel ridge co"
        );
        assert_ne!(
            normalize_party_name("Larkspur Supply Co."),
            normalize_party_name("Kestrel Ridge Holdings")
        );
    }

    #[test]
    fn next_id_skips_past_the_largest_suffix() {
        let ids = ["TXN-000007", "TXN-000012", "TRF-0003", "junk"];
        assert_eq!(
            BankState::next_id(ids.iter().copied(), "TXN-", 6),
            "TXN-000013"
        );
        assert_eq!(
            BankState::next_id(ids.iter().copied(), "DSP-", 4),
            "DSP-0001"
        );
    }
}
