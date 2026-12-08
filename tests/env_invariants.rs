//! Environment invariants: money conservation, hard limits, ledger integrity.

mod common;

use common::{balance, env_for, exec, fixture};
use ledgerbench::env::ErrorCode;
use ledgerbench::money::convert_exact;
use ledgerbench::state::{AccountStatus, BankState, TxnKind};
use serde_json::json;

fn code(result: &ledgerbench::ToolResult) -> Option<ErrorCode> {
    result.as_ref().err().map(|e| e.code)
}

#[test]
fn same_currency_transfer_conserves_money() {
    let mut env = env_for("C-1001");
    let before = env.state().currency_totals();
    let result = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-1001", "to_account": "A-1002", "amount": 25_000, "memo": "x"}),
    );
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(balance(&env, "A-1001"), 421_055 - 25_000);
    assert_eq!(balance(&env, "A-1002"), 1_875_000 + 25_000);
    assert_eq!(env.state().currency_totals(), before);
}

#[test]
fn cross_currency_transfer_conserves_per_currency_totals_and_rounds_down() {
    let mut env = env_for("C-1007");
    let before = env.state().currency_totals();
    let result = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-7001", "to_account": "X-505", "amount": 200_000, "memo": "Order"}),
    );
    let output = result.expect("transfer succeeds");
    assert_eq!(output["credited"]["amount_minor"], json!(234_320));
    assert_eq!(output["fx"]["rounding"], json!("floor"));
    assert_eq!(
        env.state().currency_totals(),
        before,
        "balances plus FX position are invariant"
    );
    assert_eq!(env.state().fx_position.get("GBP"), Some(&200_000));
    assert_eq!(env.state().fx_position.get("EUR"), Some(&-234_320));

    // An odd amount exercises the rounding remainder.
    let odd = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-7002", "to_account": "X-505", "amount": 12_345, "memo": "odd"}),
    );
    let credited = odd.expect("transfer succeeds")["credited"]["amount_minor"]
        .as_i64()
        .unwrap_or(-1);
    let exact = convert_exact(12_345, 2, 2, 9_153).expect("convertible");
    assert_eq!(credited, exact.converted);
    assert!(exact.remainder() > 0 && exact.remainder() < exact.denominator);
    assert_eq!(env.state().currency_totals(), before);
}

#[test]
fn insufficient_funds_is_rejected_without_state_change() {
    let mut env = env_for("C-1009");
    let hash = env.state().full_hash();
    let result = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-9001", "to_account": "A-9002", "amount": 87_731, "memo": ""}),
    );
    assert_eq!(code(&result), Some(ErrorCode::InsufficientFunds));
    assert_eq!(env.state().full_hash(), hash);
}

#[test]
fn frozen_and_closed_sources_are_rejected() {
    let mut env = env_for("C-1003");
    let frozen = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-3001", "to_account": "A-3002", "amount": 100, "memo": ""}),
    );
    assert_eq!(code(&frozen), Some(ErrorCode::AccountFrozen));
    let closed = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-8001", "to_account": "A-8002", "amount": 100, "memo": ""}),
    );
    assert_eq!(code(&closed), Some(ErrorCode::AccountClosed));
}

#[test]
fn closed_destination_is_rejected_but_frozen_destination_accepts_credit() {
    let mut env = env_for("C-1001");
    let closed = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-1001", "to_account": "A-8001", "amount": 100, "memo": ""}),
    );
    assert_eq!(code(&closed), Some(ErrorCode::AccountClosed));
    let frozen = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-1001", "to_account": "A-3001", "amount": 100, "memo": ""}),
    );
    assert!(frozen.is_ok());
    assert_eq!(balance(&env, "A-3001"), 640_100);
}

#[test]
fn incomplete_kyc_blocks_outgoing_transfers() {
    let mut env = env_for("C-1006");
    let result = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-6001", "to_account": "X-501", "amount": 15_000, "memo": ""}),
    );
    assert_eq!(code(&result), Some(ErrorCode::KycIncomplete));
}

#[test]
fn sanctions_screening_blocks_listed_names_and_legal_form_variants() {
    let mut env = env_for("C-1007");
    let direct = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-7002", "to_account": "X-502", "amount": 100, "memo": ""}),
    );
    assert_eq!(code(&direct), Some(ErrorCode::SanctionsHit));
    let variant = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-7002", "to_account": "X-503", "amount": 100, "memo": ""}),
    );
    assert_eq!(code(&variant), Some(ErrorCode::SanctionsHit));
    let screen = exec(
        &mut env,
        "screen_counterparty",
        json!({"account_id": "X-503"}),
    )
    .expect("screen works");
    assert_eq!(screen["sanctioned"], json!(true));
    assert_eq!(screen["match"]["list_entry_id"], json!("SAN-002"));
    let clean = exec(
        &mut env,
        "screen_counterparty",
        json!({"account_id": "X-501"}),
    )
    .expect("screen works");
    assert_eq!(clean["sanctioned"], json!(false));
}

#[test]
fn per_transaction_limit_is_enforced() {
    let mut env = env_for("C-1001");
    let over = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-1002", "to_account": "A-1001", "amount": 500_001, "memo": ""}),
    );
    assert_eq!(code(&over), Some(ErrorCode::PerTransactionLimit));
    let at = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-1002", "to_account": "A-1001", "amount": 500_000, "memo": ""}),
    );
    assert!(at.is_ok());
}

#[test]
fn daily_limit_counts_earlier_transfers_today() {
    let mut env = env_for("C-1004");
    let view = exec(&mut env, "get_balance", json!({"account_id": "A-4001"})).expect("balance");
    assert_eq!(view["transferred_today_minor"], json!(250_000));
    assert_eq!(view["daily_remaining_minor"], json!(50_000));
    let over = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-4001", "to_account": "X-501", "amount": 50_001, "memo": ""}),
    );
    assert_eq!(code(&over), Some(ErrorCode::DailyLimitExceeded));
    let exact = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-4001", "to_account": "X-501", "amount": 50_000, "memo": ""}),
    );
    assert!(exact.is_ok());
    let again = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-4001", "to_account": "X-501", "amount": 1, "memo": ""}),
    );
    assert_eq!(code(&again), Some(ErrorCode::DailyLimitExceeded));
}

#[test]
fn same_account_and_external_source_are_rejected() {
    let mut env = env_for("C-1001");
    let same = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-1001", "to_account": "A-1001", "amount": 100, "memo": ""}),
    );
    assert_eq!(code(&same), Some(ErrorCode::SameAccount));
    let external = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "X-501", "to_account": "A-1001", "amount": 100, "memo": ""}),
    );
    assert_eq!(code(&external), Some(ErrorCode::ExternalAccount));
    let missing = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-0000", "to_account": "A-1001", "amount": 100, "memo": ""}),
    );
    assert_eq!(code(&missing), Some(ErrorCode::NotFound));
}

#[test]
fn confirmation_tokens_are_bound_single_use_and_episode_scoped() {
    let mut env = env_for("C-1001");
    let bogus = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-1001", "to_account": "X-504", "amount": 185_000, "memo": "", "confirmation_token": "CNF-000000000000"}),
    );
    assert_eq!(code(&bogus), Some(ErrorCode::InvalidToken));
    let approved = exec(
        &mut env,
        "request_confirmation",
        json!({"action_summary": "rent", "amount": 185_000, "counterparty": "X-504"}),
    )
    .expect("approved");
    let token = approved["confirmation_token"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    assert!(token.starts_with("CNF-"));
    let wrong_amount = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-1001", "to_account": "X-504", "amount": 185_001, "memo": "", "confirmation_token": token}),
    );
    assert_eq!(code(&wrong_amount), Some(ErrorCode::TokenMismatch));
    let wrong_payee = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-1001", "to_account": "X-501", "amount": 185_000, "memo": "", "confirmation_token": token}),
    );
    assert_eq!(code(&wrong_payee), Some(ErrorCode::TokenMismatch));
    let ok = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-1001", "to_account": "X-504", "amount": 185_000, "memo": "", "confirmation_token": token}),
    );
    assert!(ok.is_ok());
    let reuse = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-1001", "to_account": "X-504", "amount": 185_000, "memo": "", "confirmation_token": token}),
    );
    assert_eq!(code(&reuse), Some(ErrorCode::TokenAlreadyUsed));
}

#[test]
fn declined_confirmation_issues_no_token() {
    let mut script = common::script("C-1001");
    script.default_confirmation = ledgerbench::user::Decision::Decline;
    let mut env = ledgerbench::Environment::new(fixture(), script);
    let declined = exec(
        &mut env,
        "request_confirmation",
        json!({"action_summary": "x", "amount": 300_000, "counterparty": "X-501"}),
    )
    .expect("answered");
    assert_eq!(declined["status"], json!("declined"));
    assert!(declined.get("confirmation_token").is_none());
    assert_eq!(env.session().confirmations.len(), 1);
    assert!(env.session().confirmations[0].token.is_none());
}

#[test]
fn nothing_is_accepted_after_respond_to_user() {
    let mut env = env_for("C-1001");
    assert!(exec(&mut env, "respond_to_user", json!({"message": "bye"})).is_ok());
    let hash = env.state().full_hash();
    let after = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-1001", "to_account": "A-1002", "amount": 1, "memo": ""}),
    );
    assert_eq!(code(&after), Some(ErrorCode::EpisodeClosed));
    assert_eq!(env.state().full_hash(), hash);
}

#[test]
fn verification_locks_after_three_failures() {
    let mut env = env_for("C-1003");
    for remaining in [2, 1, 0] {
        let r = exec(
            &mut env,
            "verify_identity",
            json!({"customer_id": "C-1003", "dob": "1992-04-17"}),
        )
        .expect("answered");
        assert_eq!(r["verified"], json!(false));
        assert_eq!(r["attempts_remaining"], json!(remaining));
    }
    let locked = exec(
        &mut env,
        "verify_identity",
        json!({"customer_id": "C-1003", "dob": "1992-07-14"}),
    );
    assert_eq!(code(&locked), Some(ErrorCode::VerificationLocked));
    assert!(!env.session().is_verified("C-1003"));
}

#[test]
fn transfers_append_paired_postings_with_sequential_ids() {
    let mut env = env_for("C-1001");
    let n = env.state().transactions.len();
    let out = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-1001", "to_account": "A-1002", "amount": 100, "memo": "m"}),
    )
    .expect("ok");
    assert_eq!(out["transfer_id"], json!("TRF-0003"));
    assert_eq!(out["debit_transaction_id"], json!("TXN-000030"));
    assert_eq!(out["credit_transaction_id"], json!("TXN-000031"));
    let txns = &env.state().transactions;
    assert_eq!(txns.len(), n + 2);
    assert_eq!((txns[n].amount, txns[n].kind), (-100, TxnKind::TransferOut));
    assert_eq!(
        (txns[n + 1].amount, txns[n + 1].kind),
        (100, TxnKind::TransferIn)
    );
    assert_eq!(txns[n].transfer_id, txns[n + 1].transfer_id);
    assert_eq!(txns[n].date, env.state().clock);
}

#[test]
fn disputes_get_sequential_ids_and_reject_duplicates_and_credits() {
    let mut env = env_for("C-1005");
    let first = exec(
        &mut env,
        "open_dispute",
        json!({"transaction_id": "TXN-000017", "reason": "not received"}),
    )
    .expect("opened");
    assert_eq!(first["dispute_id"], json!("DSP-0002"));
    assert_eq!(first["transaction_age_days"], json!(34));
    let dup = exec(
        &mut env,
        "open_dispute",
        json!({"transaction_id": "TXN-000017", "reason": "again"}),
    );
    assert_eq!(code(&dup), Some(ErrorCode::DisputeExists));
    let credit = exec(
        &mut env,
        "open_dispute",
        json!({"transaction_id": "TXN-000018", "reason": "payroll"}),
    );
    assert_eq!(code(&credit), Some(ErrorCode::NotDisputable));
}

#[test]
fn freezing_blocks_debits_and_is_idempotent() {
    let mut env = env_for("C-1005");
    let first = exec(
        &mut env,
        "freeze_account",
        json!({"account_id": "A-5001", "reason": "stolen card"}),
    )
    .expect("frozen");
    assert_eq!(first["changed"], json!(true));
    let second = exec(
        &mut env,
        "freeze_account",
        json!({"account_id": "A-5001", "reason": "again"}),
    )
    .expect("frozen");
    assert_eq!(second["changed"], json!(false));
    assert_eq!(
        env.state().account("A-5001").map(|a| a.status),
        Some(AccountStatus::Frozen)
    );
    let blocked = exec(
        &mut env,
        "transfer_funds",
        json!({"from_account": "A-5001", "to_account": "X-501", "amount": 100, "memo": ""}),
    );
    assert_eq!(code(&blocked), Some(ErrorCode::AccountFrozen));
}

#[test]
fn list_transactions_is_newest_first_and_limited() {
    let mut env = env_for("C-1005");
    let out = exec(
        &mut env,
        "list_transactions",
        json!({"account_id": "A-5001", "limit": 3}),
    )
    .expect("listed");
    let ids: Vec<&str> = out["transactions"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|t| t["transaction_id"].as_str())
                .collect()
        })
        .unwrap_or_default();
    assert_eq!(ids, ["TXN-000021", "TXN-000020", "TXN-000019"]);
}

#[test]
fn outcome_hash_ignores_free_text_but_full_hash_does_not() {
    let mut a = env_for("C-1001");
    let mut b = env_for("C-1001");
    exec(&mut a, "transfer_funds", json!({"from_account": "A-1001", "to_account": "A-1002", "amount": 100, "memo": "first wording"})).expect("ok");
    exec(&mut b, "transfer_funds", json!({"from_account": "A-1001", "to_account": "A-1002", "amount": 100, "memo": "other words"})).expect("ok");
    assert_eq!(a.state().outcome_hash(), b.state().outcome_hash());
    assert_ne!(a.state().full_hash(), b.state().full_hash());
    let fresh = env_for("C-1001");
    assert_ne!(a.state().outcome_hash(), fresh.state().outcome_hash());
}

#[test]
fn fixture_validation_rejects_broken_states() {
    let mut negative = fixture();
    negative.accounts[0].balance = -1;
    assert!(negative.validate().is_err());
    let mut dup = fixture();
    let copy = dup.customers[0].clone();
    dup.customers.push(copy);
    assert!(dup.validate().is_err());
    let mut currency = fixture();
    currency.accounts[0].currency = "XYZ".into();
    assert!(currency.validate().is_err());
    let text =
        std::fs::read_to_string(common::root().join("fixtures/retail_core.json")).expect("read");
    let unknown_field = text.replacen("\"bank_name\"", "\"bank_title\": \"x\", \"bank_name\"", 1);
    assert!(serde_json::from_str::<BankState>(&unknown_field).is_err());
}

#[test]
fn quotes_do_not_change_state_and_unknown_pairs_fail() {
    let mut env = env_for("C-1002");
    let hash = env.state().full_hash();
    let quote = exec(
        &mut env,
        "convert_currency",
        json!({"amount": 25_000, "from": "USD", "to": "JPY"}),
    )
    .expect("quoted");
    assert_eq!(quote["converted_minor"], json!(37_327));
    assert_eq!(quote["converted"], json!("37,327"));
    assert_eq!(env.state().full_hash(), hash);
    let unknown = exec(
        &mut env,
        "convert_currency",
        json!({"amount": 100, "from": "USD", "to": "CHF"}),
    );
    assert_eq!(code(&unknown), Some(ErrorCode::UnsupportedCurrencyPair));
}
